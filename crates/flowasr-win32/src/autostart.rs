use std::path::Path;

/// Current-user Windows login auto-start registry subkey (requires zero Administrator privileges).
pub const RUN_REGISTRY_SUBKEY: &str = r"Software\Microsoft\Windows\CurrentVersion\Run";

/// Default registry value name under `HKCU\Software\Microsoft\Windows\CurrentVersion\Run`.
pub const DEFAULT_VALUE_NAME: &str = "FlowASR";

/// Formats an executable path into a properly quoted Windows `Run` registry command string.
/// Strips Windows extended-length `\\?\` prefixes when present so Explorer launches cleanly.
pub fn format_run_command(exe_path: &Path) -> String {
    let raw = exe_path.to_string_lossy();
    let trimmed = raw.trim().trim_matches('"');
    let normalized = trimmed
        .strip_prefix(r"\\?\UNC\")
        .map(|rest| format!(r"\\{rest}"))
        .or_else(|| trimmed.strip_prefix(r"\\?\").map(str::to_string))
        .unwrap_or_else(|| trimmed.to_string());
    format!("\"{normalized}\"")
}

#[cfg(windows)]
pub mod win32_autostart {
    use super::{format_run_command, DEFAULT_VALUE_NAME, RUN_REGISTRY_SUBKEY};
    use crate::win32_util::to_wide_null;
    use flowasr_core::traits::HostError;
    use std::path::{Path, PathBuf};
    use std::ptr::null_mut;
    use windows_sys::Win32::Foundation::{ERROR_FILE_NOT_FOUND, ERROR_SUCCESS};
    use windows_sys::Win32::System::Registry::{
        RegCloseKey, RegCreateKeyExW, RegDeleteValueW, RegOpenKeyExW, RegQueryValueExW,
        RegSetValueExW, HKEY, HKEY_CURRENT_USER, KEY_QUERY_VALUE, KEY_SET_VALUE,
        REG_OPTION_NON_VOLATILE, REG_SZ,
    };

    /// Manages FlowASR's current-user Windows login auto-start entry under
    /// `HKCU\Software\Microsoft\Windows\CurrentVersion\Run`.
    #[derive(Debug, Clone)]
    pub struct AutoStartRegistry {
        subkey: String,
        value_name: String,
    }

    impl Default for AutoStartRegistry {
        fn default() -> Self {
            Self::new()
        }
    }

    impl AutoStartRegistry {
        pub fn new() -> Self {
            Self {
                subkey: RUN_REGISTRY_SUBKEY.to_string(),
                value_name: DEFAULT_VALUE_NAME.to_string(),
            }
        }

        /// Creates a registry helper targeting a custom value name under `HKCU\...\Run`
        /// (useful for isolated automated tests that must not modify the real `FlowASR` entry).
        pub fn with_value_name(value_name: impl Into<String>) -> Self {
            Self {
                subkey: RUN_REGISTRY_SUBKEY.to_string(),
                value_name: value_name.into(),
            }
        }

        /// Creates a registry helper targeting a custom HKCU subkey and value name (for error-path tests).
        pub fn with_subkey_and_value(
            subkey: impl Into<String>,
            value_name: impl Into<String>,
        ) -> Self {
            Self {
                subkey: subkey.into(),
                value_name: value_name.into(),
            }
        }

        /// Queries whether the current-user login auto-start registry value is present and non-empty.
        pub fn is_enabled(&self) -> Result<bool, HostError> {
            Ok(self
                .read_command()?
                .map(|cmd| !cmd.trim().is_empty())
                .unwrap_or(false))
        }

        /// Reads the raw command string stored in the registry value, or `Ok(None)` if absent.
        pub fn read_command(&self) -> Result<Option<String>, HostError> {
            let subkey_wide = to_wide_null(&self.subkey);
            let value_wide = to_wide_null(&self.value_name);

            unsafe {
                let mut hkey: HKEY = null_mut();
                let open_status = RegOpenKeyExW(
                    HKEY_CURRENT_USER,
                    subkey_wide.as_ptr(),
                    0,
                    KEY_QUERY_VALUE,
                    &mut hkey,
                );
                if open_status == ERROR_FILE_NOT_FOUND {
                    return Ok(None);
                }
                if open_status != ERROR_SUCCESS {
                    return Err(HostError::System(format!(
                        "RegOpenKeyExW(HKCU\\{}) failed with Win32 error {open_status}",
                        self.subkey
                    )));
                }

                let mut value_type: u32 = 0;
                let mut byte_len: u32 = 0;
                let query_len_status = RegQueryValueExW(
                    hkey,
                    value_wide.as_ptr(),
                    null_mut(),
                    &mut value_type,
                    null_mut(),
                    &mut byte_len,
                );

                if query_len_status == ERROR_FILE_NOT_FOUND {
                    RegCloseKey(hkey);
                    return Ok(None);
                }
                if query_len_status != ERROR_SUCCESS {
                    RegCloseKey(hkey);
                    return Err(HostError::System(format!(
                        "RegQueryValueExW({}) failed with Win32 error {query_len_status}",
                        self.value_name
                    )));
                }

                if byte_len == 0 {
                    RegCloseKey(hkey);
                    return Ok(Some(String::new()));
                }

                let wide_len = (byte_len as usize).div_ceil(2);
                let mut buf = vec![0u16; wide_len];
                let mut actual_bytes = (buf.len() * 2) as u32;
                let query_status = RegQueryValueExW(
                    hkey,
                    value_wide.as_ptr(),
                    null_mut(),
                    &mut value_type,
                    buf.as_mut_ptr() as *mut u8,
                    &mut actual_bytes,
                );
                RegCloseKey(hkey);

                if query_status != ERROR_SUCCESS {
                    return Err(HostError::System(format!(
                        "RegQueryValueExW({}) read failed with Win32 error {query_status}",
                        self.value_name
                    )));
                }

                let valid_units = (actual_bytes as usize) / 2;
                let slice = &buf[..valid_units.min(buf.len())];
                let end = slice.iter().position(|&c| c == 0).unwrap_or(slice.len());
                Ok(Some(String::from_utf16_lossy(&slice[..end])))
            }
        }

        /// Enables or disables the current-user Windows login auto-start entry.
        pub fn set_enabled(&self, enabled: bool, exe_path: &Path) -> Result<(), HostError> {
            if enabled {
                self.enable(exe_path)
            } else {
                self.disable()
            }
        }

        /// Enables auto-start using the currently running executable path.
        pub fn set_enabled_for_current_exe(&self, enabled: bool) -> Result<(), HostError> {
            if enabled {
                let exe: PathBuf = std::env::current_exe().map_err(|e| {
                    HostError::System(format!("failed to resolve current executable path: {e}"))
                })?;
                self.enable(&exe)
            } else {
                self.disable()
            }
        }

        /// Writes the quoted executable command to `HKCU\Software\Microsoft\Windows\CurrentVersion\Run`.
        pub fn enable(&self, exe_path: &Path) -> Result<(), HostError> {
            let subkey_wide = to_wide_null(&self.subkey);
            let value_wide = to_wide_null(&self.value_name);
            let command_wide = to_wide_null(&format_run_command(exe_path));

            unsafe {
                let mut hkey: HKEY = null_mut();
                let status = RegCreateKeyExW(
                    HKEY_CURRENT_USER,
                    subkey_wide.as_ptr(),
                    0,
                    null_mut(),
                    REG_OPTION_NON_VOLATILE,
                    KEY_SET_VALUE,
                    null_mut(),
                    &mut hkey,
                    null_mut(),
                );
                if status != ERROR_SUCCESS {
                    return Err(HostError::System(format!(
                        "RegCreateKeyExW(HKCU\\{}) failed with Win32 error {status}",
                        self.subkey
                    )));
                }

                let data_bytes = (command_wide.len() * std::mem::size_of::<u16>()) as u32;
                let set_status = RegSetValueExW(
                    hkey,
                    value_wide.as_ptr(),
                    0,
                    REG_SZ,
                    command_wide.as_ptr() as *const u8,
                    data_bytes,
                );
                RegCloseKey(hkey);

                if set_status != ERROR_SUCCESS {
                    return Err(HostError::System(format!(
                        "RegSetValueExW({}) failed with Win32 error {set_status}",
                        self.value_name
                    )));
                }
                Ok(())
            }
        }

        /// Removes the auto-start registry entry if present (idempotent if already absent).
        pub fn disable(&self) -> Result<(), HostError> {
            let subkey_wide = to_wide_null(&self.subkey);
            let value_wide = to_wide_null(&self.value_name);

            unsafe {
                let mut hkey: HKEY = null_mut();
                let open_status = RegOpenKeyExW(
                    HKEY_CURRENT_USER,
                    subkey_wide.as_ptr(),
                    0,
                    KEY_SET_VALUE,
                    &mut hkey,
                );
                if open_status == ERROR_FILE_NOT_FOUND {
                    return Ok(());
                }
                if open_status != ERROR_SUCCESS {
                    return Err(HostError::System(format!(
                        "RegOpenKeyExW(HKCU\\{}) failed with Win32 error {open_status}",
                        self.subkey
                    )));
                }

                let del_status = RegDeleteValueW(hkey, value_wide.as_ptr());
                RegCloseKey(hkey);

                if del_status == ERROR_SUCCESS || del_status == ERROR_FILE_NOT_FOUND {
                    Ok(())
                } else {
                    Err(HostError::System(format!(
                        "RegDeleteValueW({}) failed with Win32 error {del_status}",
                        self.value_name
                    )))
                }
            }
        }
    }
}
