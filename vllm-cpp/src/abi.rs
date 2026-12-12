use crate::{abi_version, expected_abi_version, Error};

pub(crate) fn check_abi() -> Result<(), Error> {
    static ABI: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    let actual = *ABI.get_or_init(abi_version);
    let expected = expected_abi_version();
    if actual != expected {
        return Err(Error::AbiMismatch { expected, actual });
    }
    Ok(())
}
