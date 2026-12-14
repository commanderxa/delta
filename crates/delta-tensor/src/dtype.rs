#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    /// 8-bit float: 4 exponent bits, 3 mantissa bits, finite only (no inf),
    /// like PyTorch's `float8_e4m3fn`. A storage format: compute in a wider dtype.
    F8E4M3,
    F16,
    BF16,
    F32,
    F64,
}

impl DType {
    pub fn size(self) -> usize {
        match self {
            DType::F8E4M3 => 1,
            DType::F16 => 2,
            DType::BF16 => 2,
            DType::F32 => 4,
            DType::F64 => 8,
        }
    }

    pub fn is_float(self) -> bool {
        match self {
            DType::F8E4M3 => true,
            DType::F16 => true,
            DType::BF16 => true,
            DType::F32 => true,
            DType::F64 => true,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            DType::F8E4M3 => "float8_e4m3fn",
            DType::F16 => "float16",
            DType::BF16 => "bfloat16",
            DType::F32 => "float32",
            DType::F64 => "float64",
        }
    }

    pub fn rank(self) -> u8 {
        match self {
            DType::F8E4M3 => 1,
            DType::F16 => 2,
            DType::BF16 => 3,
            DType::F32 => 4,
            DType::F64 => 5,
        }
    }

    pub fn is_storage_only(self) -> bool {
        match self {
            DType::F8E4M3 => true,
            _ => false,
        }
    }
}

#[derive(Debug)]
pub enum PromoteError {
    NeedsExplicitCast(DType, DType),
}

/// Result dtype of a binary op between two tensors.
pub fn promote(a: DType, b: DType) -> Result<DType, PromoteError> {
    if a == b {
        return Ok(a);
    }
    if a.is_storage_only() || b.is_storage_only() {
        // f8, f4
        return Err(PromoteError::NeedsExplicitCast(a, b));
    }
    match (a, b) {
        (DType::F16, DType::BF16) | (DType::BF16, DType::F16) => Ok(DType::F32),
        _ => Ok(if a.rank() >= b.rank() { a } else { b }),
    }
}

/// The dtype used when none is given: by `tensor`, `from_vec` and op results.
pub fn default_dtype() -> DType {
    DType::F64
}
