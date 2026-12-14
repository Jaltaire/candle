use candle_core::quantized::{gguf_file, GgmlDType, QMatMul, QTensor};
use candle_core::{Device, Module, Result, Tensor};
use std::path::PathBuf;
use std::sync::Arc;

const TENSORS: [(&str, GgmlDType, (usize, usize)); 5] = [
    ("f32", GgmlDType::F32, (3, 64)),
    ("f16", GgmlDType::F16, (5, 64)),
    ("q8_0", GgmlDType::Q8_0, (7, 64)),
    ("q4k", GgmlDType::Q4K, (9, 256)),
    ("q6k", GgmlDType::Q6K, (11, 512)),
];

struct TempFile(PathBuf);

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn write_model(name: &str) -> Result<TempFile> {
    let path = std::env::temp_dir().join(format!(
        "candle-gguf-mapped-{}-{name}.gguf",
        std::process::id()
    ));
    let mut tensors = Vec::new();
    for (index, (_, dtype, (rows, cols))) in TENSORS.iter().enumerate() {
        let values: Vec<f32> = (0..rows * cols)
            .map(|v| ((v * 7 + index * 3) % 23) as f32 / 23.0 - 0.5)
            .collect();
        let tensor = Tensor::from_vec(values, (*rows, *cols), &Device::Cpu)?;
        tensors.push(QTensor::quantize(&tensor, *dtype)?);
    }
    let named: Vec<(&str, &QTensor)> = TENSORS
        .iter()
        .zip(tensors.iter())
        .map(|((name, _, _), tensor)| (*name, tensor))
        .collect();
    let architecture = gguf_file::Value::String("test".to_string());
    let mut file = std::fs::File::create(&path)?;
    gguf_file::write(
        &mut file,
        &[("general.architecture", &architecture)],
        &named,
    )?;
    Ok(TempFile(path))
}

fn read_copied(path: &PathBuf, device: &Device) -> Result<Vec<QTensor>> {
    let mut file = std::fs::File::open(path)?;
    let content = gguf_file::Content::read(&mut file)?;
    assert!(!content.is_mapped());
    TENSORS
        .iter()
        .map(|(name, _, _)| content.tensor(&mut file, name, device))
        .collect()
}

fn read_mapped(path: &PathBuf, device: &Device) -> Result<Vec<QTensor>> {
    let mut file = std::fs::File::open(path)?;
    let content = unsafe { gguf_file::Content::read_mapped(&file)? };
    assert!(content.is_mapped());
    TENSORS
        .iter()
        .map(|(name, _, _)| content.tensor(&mut file, name, device))
        .collect()
}

fn assert_same_tensors(device: &Device, name: &str) -> Result<()> {
    let model = write_model(name)?;
    let copied = read_copied(&model.0, device)?;
    let mapped = read_mapped(&model.0, device)?;
    for ((copied, mapped), (_, dtype, _)) in copied.iter().zip(mapped.iter()).zip(TENSORS) {
        assert_eq!(mapped.dtype(), dtype);
        assert_eq!(mapped.shape(), copied.shape());
        assert_eq!(
            mapped.storage_size_in_bytes(),
            copied.storage_size_in_bytes()
        );
        assert_eq!(mapped.data()?, copied.data()?);
        assert_eq!(
            mapped.dequantize(device)?.to_vec2::<f32>()?,
            copied.dequantize(device)?.to_vec2::<f32>()?
        );
    }
    Ok(())
}

fn assert_same_products(device: &Device, name: &str) -> Result<()> {
    let model = write_model(name)?;
    let copied = read_copied(&model.0, device)?;
    let mapped = read_mapped(&model.0, device)?;
    for ((copied, mapped), (_, _, (_, cols))) in copied.into_iter().zip(mapped).zip(TENSORS) {
        let ids = Tensor::new(&[0u32, 2, 1], device)?;
        assert_eq!(
            mapped.embedding(&ids)?.to_vec2::<f32>()?,
            copied.embedding(&ids)?.to_vec2::<f32>()?
        );
        let from_copy = QMatMul::from_arc(Arc::new(copied))?;
        let from_mapping = QMatMul::from_arc(Arc::new(mapped))?;
        for m in [1, 9] {
            let input: Vec<f32> = (0..m * cols).map(|v| (v % 11) as f32 / 11.0).collect();
            let input = Tensor::from_vec(input, (m, cols), device)?;
            assert_eq!(
                from_mapping.forward(&input)?.to_vec2::<f32>()?,
                from_copy.forward(&input)?.to_vec2::<f32>()?
            );
        }
    }
    Ok(())
}

#[test]
fn mapped_tensors_match_copied_tensors_cpu() -> Result<()> {
    assert_same_tensors(&Device::Cpu, "tensors-cpu")
}

#[test]
fn mapped_tensors_match_copied_products_cpu() -> Result<()> {
    assert_same_products(&Device::Cpu, "products-cpu")
}

#[test]
fn mapped_tensor_past_the_end_of_the_file_is_refused_cpu() -> Result<()> {
    let model = write_model("truncated-cpu")?;
    let length = std::fs::metadata(&model.0)?.len();
    std::fs::OpenOptions::new()
        .write(true)
        .open(&model.0)?
        .set_len(length - 64)?;
    let mut file = std::fs::File::open(&model.0)?;
    let content = unsafe { gguf_file::Content::read_mapped(&file)? };
    let error = content
        .tensor(&mut file, "q6k", &Device::Cpu)
        .expect_err("the last tensor no longer fits in the file");
    assert!(format!("{error}").contains("remaining in file"), "{error}");
    content.tensor(&mut file, "f32", &Device::Cpu)?;
    Ok(())
}

#[test]
fn mapped_content_refuses_a_missing_tensor() -> Result<()> {
    let model = write_model("missing")?;
    let mut file = std::fs::File::open(&model.0)?;
    let content = unsafe { gguf_file::Content::read_mapped(&file)? };
    let error = content
        .tensor(&mut file, "absent", &Device::Cpu)
        .expect_err("the tensor is not in the file");
    assert!(
        format!("{error}").contains("cannot find tensor info for absent"),
        "{error}"
    );
    Ok(())
}

#[test]
fn mapped_content_refuses_a_file_that_is_not_gguf() -> Result<()> {
    let path = std::env::temp_dir().join(format!(
        "candle-gguf-mapped-{}-not-gguf.gguf",
        std::process::id()
    ));
    std::fs::write(&path, b"not a gguf file at all")?;
    let file = TempFile(path);
    let opened = std::fs::File::open(&file.0)?;
    assert!(unsafe { gguf_file::Content::read_mapped(&opened) }.is_err());
    Ok(())
}

#[cfg(feature = "metal")]
mod metal {
    use super::*;
    use candle_core::quantized::metal::QMetalStorage;

    #[test]
    fn mapped_tensors_match_copied_tensors_metal() -> Result<()> {
        assert_same_tensors(&Device::new_metal(0)?, "tensors-metal")
    }

    #[test]
    fn mapped_tensors_match_copied_products_metal() -> Result<()> {
        assert_same_products(&Device::new_metal(0)?, "products-metal")
    }

    #[test]
    fn mapped_tensors_outlive_their_content_and_file_metal() -> Result<()> {
        let device = Device::new_metal(0)?;
        let model = write_model("outlive-metal")?;
        let expected = read_copied(&model.0, &device)?;
        let mapped = read_mapped(&model.0, &device)?;
        std::fs::remove_file(&model.0)?;
        let input = Tensor::from_vec(
            (0..512).map(|v| (v % 5) as f32 / 5.0).collect::<Vec<_>>(),
            (1, 512),
            &device,
        )?;
        let last = TENSORS.len() - 1;
        let from_mapping = QMatMul::from_qtensor(mapped.into_iter().nth(last).unwrap())?;
        let from_copy = QMatMul::from_qtensor(expected.into_iter().nth(last).unwrap())?;
        assert_eq!(
            from_mapping.forward(&input)?.to_vec2::<f32>()?,
            from_copy.forward(&input)?.to_vec2::<f32>()?
        );
        Ok(())
    }

    #[test]
    fn mapped_tensor_past_the_end_of_the_file_is_refused_metal() -> Result<()> {
        let device = Device::new_metal(0)?;
        let model = write_model("truncated-metal")?;
        let length = std::fs::metadata(&model.0)?.len();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&model.0)?
            .set_len(length - 64)?;
        let mut file = std::fs::File::open(&model.0)?;
        let content = unsafe { gguf_file::Content::read_mapped(&file)? };
        let error = content
            .tensor(&mut file, "q6k", &device)
            .expect_err("the last tensor no longer fits in the file");
        assert!(format!("{error}").contains("remaining in file"), "{error}");
        content.tensor(&mut file, "f32", &device)?;
        Ok(())
    }

    #[test]
    fn buffer_range_must_fit_in_its_buffer_metal() -> Result<()> {
        let device = Device::new_metal(0)?;
        let Device::Metal(metal) = &device else {
            unreachable!()
        };
        let buffer = metal.new_buffer_with_data(&[0u8; 68])?;
        let fits =
            QMetalStorage::from_buffer_range(metal, buffer.clone(), 34, 34, GgmlDType::Q8_0)?;
        assert_eq!(fits.offset(), 34);
        assert_eq!(fits.storage_size_in_bytes(), 34);
        for (offset, size) in [(35, 34), (0, 69), (usize::MAX, 2)] {
            let error = QMetalStorage::from_buffer_range(
                metal,
                buffer.clone(),
                offset,
                size,
                GgmlDType::Q8_0,
            )
            .err()
            .expect("the range does not fit in the buffer");
            assert!(format!("{error}").contains("does not fit"), "{error}");
        }
        Ok(())
    }
}
