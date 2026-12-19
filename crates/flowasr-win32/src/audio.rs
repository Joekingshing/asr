//! 16 kHz mono WASAPI microphone capture, sample format decoding, and streaming anti-aliased resampling.

use std::f64::consts::PI;

pub const TARGET_SAMPLE_RATE_HZ: u32 = 16_000;

/// Sample encoding of an incoming audio capture stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SampleEncoding {
    Float32,
    Int16,
    Int32,
    UInt8,
}

impl SampleEncoding {
    pub const fn bytes_per_sample(self) -> usize {
        match self {
            Self::Float32 | Self::Int32 => 4,
            Self::Int16 => 2,
            Self::UInt8 => 1,
        }
    }
}

/// Mix format reported by the OS capture endpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioInputFormat {
    pub sample_rate_hz: u32,
    pub channels: u16,
    pub encoding: SampleEncoding,
}

impl AudioInputFormat {
    pub const fn bytes_per_frame(self) -> usize {
        self.channels as usize * self.encoding.bytes_per_sample()
    }
}

/// Stateful streaming converter downmixing arbitrary-channel PCM (`Float32`/`Int16`/`Int32`/`UInt8`)
/// to mono and anti-alias resampling to 16 kHz `f32` in `[-1.0, 1.0]`.
pub struct Pcm16kConverter {
    format: AudioInputFormat,
    step: f64,
    cutoff: f64,
    half_width: usize,
    mono_buf: Vec<f32>,
    src_pos: f64,
}

impl Pcm16kConverter {
    pub fn new(format: AudioInputFormat) -> Result<Self, String> {
        if format.sample_rate_hz == 0 {
            return Err("invalid audio sample rate 0 Hz".to_string());
        }
        if format.channels == 0 {
            return Err("invalid audio channel count 0".to_string());
        }

        let src_rate = f64::from(format.sample_rate_hz);
        let dst_rate = f64::from(TARGET_SAMPLE_RATE_HZ);
        let step = src_rate / dst_rate;
        let cutoff = (dst_rate / src_rate).min(1.0) * 0.90;
        let half_width = ((12.0 / cutoff).ceil() as usize).clamp(12, 48);

        Ok(Self {
            format,
            step,
            cutoff,
            half_width,
            mono_buf: Vec::with_capacity(4096),
            src_pos: 0.0,
        })
    }

    pub fn format(&self) -> AudioInputFormat {
        self.format
    }

    /// Decodes interleaved raw PCM bytes into 16 kHz mono `f32` samples appended to `out`.
    pub fn push_interleaved_bytes(&mut self, bytes: &[u8], out: &mut Vec<f32>) {
        if self.format.sample_rate_hz == TARGET_SAMPLE_RATE_HZ {
            Self::decode_mono_frames(self.format, bytes, out);
            return;
        }
        Self::decode_mono_frames(self.format, bytes, &mut self.mono_buf);
        self.resample_available(out);
    }

    fn decode_mono_frames(format: AudioInputFormat, bytes: &[u8], dst: &mut Vec<f32>) {
        let frame_bytes = format.bytes_per_frame();
        if frame_bytes == 0 || bytes.len() < frame_bytes {
            return;
        }
        let num_frames = bytes.len() / frame_bytes;
        let channels = format.channels as usize;
        let inv_channels = 1.0f32 / channels as f32;
        let sample_bytes = format.encoding.bytes_per_sample();

        dst.reserve(num_frames);
        for f in 0..num_frames {
            let mut sum = 0.0f32;
            let base = f * frame_bytes;
            for c in 0..channels {
                let s_off = base + c * sample_bytes;
                sum += decode_sample(format.encoding, &bytes[s_off..s_off + sample_bytes]);
            }
            dst.push((sum * inv_channels).clamp(-1.0, 1.0));
        }
    }

    /// Injects `input_frames` of silence (used for `AUDCLNT_BUFFERFLAGS_SILENT`) without reading buffers.
    pub fn push_silence_frames(&mut self, input_frames: usize, out: &mut Vec<f32>) {
        if input_frames == 0 {
            return;
        }
        if self.format.sample_rate_hz == TARGET_SAMPLE_RATE_HZ {
            out.resize(out.len() + input_frames, 0.0);
            return;
        }
        self.mono_buf
            .resize(self.mono_buf.len() + input_frames, 0.0);
        self.resample_available(out);
    }

    fn resample_available(&mut self, out: &mut Vec<f32>) {
        let len = self.mono_buf.len();
        let hw = self.half_width;
        let hw_f = hw as f64;
        if len <= hw {
            return;
        }

        let limit = (len - hw) as f64;
        while self.src_pos < limit {
            let center = self.src_pos;
            let center_floor = center.floor() as isize;
            let i_start = (center_floor - hw as isize).max(0) as usize;
            let i_end = ((center_floor as usize) + hw + 1).min(len);

            let mut acc = 0.0f64;
            let mut w_sum = 0.0f64;
            for (idx, &sample) in self.mono_buf[i_start..i_end].iter().enumerate() {
                let i = i_start + idx;
                let x = i as f64 - center;
                let u = x / hw_f;
                if u.abs() >= 1.0 {
                    continue;
                }
                // Blackman window provides ~58 dB stopband attenuation to prevent aliasing.
                let win = 0.42 + 0.50 * (PI * u).cos() + 0.08 * (2.0 * PI * u).cos();
                let sinc = if x.abs() < 1e-9 {
                    self.cutoff
                } else {
                    (PI * self.cutoff * x).sin() / (PI * x)
                };
                let w = sinc * win;
                acc += f64::from(sample) * w;
                w_sum += w;
            }

            let y = if w_sum.abs() > 1e-12 {
                (acc / w_sum) as f32
            } else {
                0.0
            };
            out.push(y.clamp(-1.0, 1.0));
            self.src_pos += self.step;
        }

        // Compact already-consumed history while keeping `half_width + 1` samples behind `src_pos`.
        let consumed = (self.src_pos.floor() as usize).saturating_sub(hw + 1);
        if consumed >= 1024 {
            self.mono_buf.drain(..consumed);
            self.src_pos -= consumed as f64;
        }
    }
}

#[inline]
fn decode_sample(encoding: SampleEncoding, slice: &[u8]) -> f32 {
    match encoding {
        SampleEncoding::Float32 => {
            let v = f32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]);
            if v.is_finite() {
                v
            } else {
                0.0
            }
        }
        SampleEncoding::Int16 => {
            let v = i16::from_le_bytes([slice[0], slice[1]]);
            f32::from(v) / 32768.0
        }
        SampleEncoding::Int32 => {
            let v = i32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]);
            (f64::from(v) / 2_147_483_648.0) as f32
        }
        SampleEncoding::UInt8 => (f32::from(slice[0]) - 128.0) / 128.0,
    }
}

/// Returns `true` when an `IMMNotificationClient` state-change or removal event should trigger
/// reopening the active WASAPI microphone capture endpoint.
///
/// Filtering against the active capture device ID prevents unrelated playback endpoints (speakers,
/// HDMI monitors, Bluetooth output) from causing unnecessary microphone close/reopen dropouts.
pub fn should_reopen_for_device_event(
    active_capture_device_id: Option<&str>,
    event_device_id: Option<&str>,
) -> bool {
    let Some(ev_id) = event_device_id.map(str::trim).filter(|s| !s.is_empty()) else {
        return false;
    };
    match active_capture_device_id
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(active_id) => active_id.eq_ignore_ascii_case(ev_id),
        // Fallback if the active device ID was unavailable: only match Windows capture endpoints
        // (`{0.0.1.00000000}.*`), ignoring render endpoints (`{0.0.0.00000000}.*`).
        None => ev_id.starts_with("{0.0.1."),
    }
}

#[cfg(windows)]
pub mod win32_wasapi {
    use super::{
        should_reopen_for_device_event, AudioInputFormat, Pcm16kConverter, SampleEncoding,
    };
    use flowasr_core::traits::{AudioFrameEvent, AudioStreamHandle, HostError};
    use std::ffi::c_void;
    use std::ptr;
    use std::slice;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc::{self, Sender};
    use std::sync::{Arc, Mutex};
    use std::thread;
    use std::time::Duration;
    use windows::core::{implement, PCWSTR};
    use windows::Win32::Foundation::{CloseHandle, HANDLE, PROPERTYKEY, WAIT_OBJECT_0};
    use windows::Win32::Media::Audio::{
        eAll, eCapture, eCommunications, eConsole, EDataFlow, ERole, IAudioCaptureClient,
        IAudioClient, IMMDevice, IMMDeviceEnumerator, IMMNotificationClient,
        IMMNotificationClient_Impl, MMDeviceEnumerator, AUDCLNT_BUFFERFLAGS_SILENT,
        AUDCLNT_E_DEVICE_INVALIDATED, AUDCLNT_E_ENDPOINT_CREATE_FAILED,
        AUDCLNT_E_SERVICE_NOT_RUNNING, AUDCLNT_SHAREMODE_SHARED,
        AUDCLNT_STREAMFLAGS_EVENTCALLBACK, DEVICE_STATE, WAVEFORMATEX, WAVEFORMATEXTENSIBLE,
        WAVE_FORMAT_PCM,
    };
    use windows::Win32::Media::KernelStreaming::{
        KSDATAFORMAT_SUBTYPE_PCM, WAVE_FORMAT_EXTENSIBLE,
    };
    use windows::Win32::Media::Multimedia::{
        KSDATAFORMAT_SUBTYPE_IEEE_FLOAT, WAVE_FORMAT_IEEE_FLOAT,
    };
    use windows::Win32::System::Com::{
        CoCreateInstance, CoInitializeEx, CoTaskMemFree, CoUninitialize, CLSCTX_ALL,
        COINIT_MULTITHREADED,
    };
    use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

    /// 40 ms of 16 kHz mono audio per emitted `AudioFrameEvent::Pcm16k` packet.
    const PACKET_SAMPLES_16K: usize = 640;
    /// Shared-mode WASAPI buffer duration: 100 ms (in 100-nanosecond units).
    const BUFFER_DURATION_100NS: i64 = 1_000_000;
    /// Maximum retries when attempting seamless hot-swap after default device disconnect/change.
    const RECONNECT_MAX_ATTEMPTS: usize = 6;

    #[implement(IMMNotificationClient)]
    struct CaptureDeviceNotifier {
        device_changed: Arc<AtomicBool>,
        active_device_id: Arc<Mutex<Option<String>>>,
    }

    impl CaptureDeviceNotifier {
        fn handle_endpoint_event(&self, pwstrdeviceid: &PCWSTR) {
            let event_id = unsafe { pwstrdeviceid.to_string().ok() };
            let active_id = self.active_device_id.lock().ok().and_then(|g| g.clone());
            if should_reopen_for_device_event(active_id.as_deref(), event_id.as_deref()) {
                self.device_changed.store(true, Ordering::Release);
            }
        }
    }

    #[allow(non_snake_case)]
    impl IMMNotificationClient_Impl for CaptureDeviceNotifier_Impl {
        fn OnDeviceStateChanged(
            &self,
            pwstrdeviceid: &PCWSTR,
            _dwnewstate: DEVICE_STATE,
        ) -> windows::core::Result<()> {
            self.handle_endpoint_event(pwstrdeviceid);
            Ok(())
        }

        fn OnDeviceAdded(&self, _pwstrdeviceid: &PCWSTR) -> windows::core::Result<()> {
            Ok(())
        }

        fn OnDeviceRemoved(&self, pwstrdeviceid: &PCWSTR) -> windows::core::Result<()> {
            self.handle_endpoint_event(pwstrdeviceid);
            Ok(())
        }

        fn OnDefaultDeviceChanged(
            &self,
            flow: EDataFlow,
            _role: ERole,
            _pwstrdefaultdeviceid: &PCWSTR,
        ) -> windows::core::Result<()> {
            if flow == eCapture || flow == eAll {
                self.device_changed.store(true, Ordering::Release);
            }
            Ok(())
        }

        fn OnPropertyValueChanged(
            &self,
            _pwstrdeviceid: &PCWSTR,
            _key: &PROPERTYKEY,
        ) -> windows::core::Result<()> {
            Ok(())
        }
    }

    struct ComInitGuard {
        should_uninit: bool,
    }

    impl ComInitGuard {
        fn init_multithreaded() -> Result<Self, String> {
            let hr = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
            if hr.is_ok() {
                Ok(Self {
                    should_uninit: true,
                })
            } else if hr == windows::Win32::Foundation::RPC_E_CHANGED_MODE {
                Ok(Self {
                    should_uninit: false,
                })
            } else {
                Err(format!("CoInitializeEx failed: {hr:?}"))
            }
        }
    }

    impl Drop for ComInitGuard {
        fn drop(&mut self) {
            if self.should_uninit {
                unsafe { CoUninitialize() };
            }
        }
    }

    struct CoTaskMemGuard(*mut WAVEFORMATEX);

    impl Drop for CoTaskMemGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe { CoTaskMemFree(Some(self.0 as *const c_void)) };
            }
        }
    }

    struct EventHandleGuard(HANDLE);

    impl Drop for EventHandleGuard {
        fn drop(&mut self) {
            if !self.0.is_invalid() {
                unsafe {
                    let _ = CloseHandle(self.0);
                }
            }
        }
    }

    struct ActiveCapture {
        device_id: Option<String>,
        audio_client: IAudioClient,
        capture_client: IAudioCaptureClient,
        converter: Pcm16kConverter,
        event: Option<EventHandleGuard>,
    }

    impl Drop for ActiveCapture {
        fn drop(&mut self) {
            unsafe {
                let _ = self.audio_client.Stop();
            }
        }
    }

    /// Starts native 16 kHz mono WASAPI capture from the Windows default microphone.
    ///
    /// Returns immediately with `Err(HostError::AudioCapture)` if no capture endpoint can be
    /// initialized. Resilient to default microphone changes and device disconnects.
    pub fn start_wasapi_capture() -> Result<AudioStreamHandle, HostError> {
        let (tx, handle, stop_flag) = AudioStreamHandle::channel();
        let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<(), String>>(1);

        thread::Builder::new()
            .name("flowasr-wasapi-capture".to_string())
            .spawn(move || {
                capture_thread_main(tx, stop_flag, ready_tx);
            })
            .map_err(|e| {
                HostError::AudioCapture(format!("failed to spawn WASAPI capture thread: {e}"))
            })?;

        match ready_rx.recv_timeout(Duration::from_secs(3)) {
            Ok(Ok(())) => Ok(handle),
            Ok(Err(msg)) => Err(HostError::AudioCapture(msg)),
            Err(_) => Err(HostError::AudioCapture(
                "timed out initializing default WASAPI microphone".to_string(),
            )),
        }
    }

    fn capture_thread_main(
        tx: Sender<AudioFrameEvent>,
        stop_flag: Arc<AtomicBool>,
        ready_tx: mpsc::SyncSender<Result<(), String>>,
    ) {
        let _com = match ComInitGuard::init_multithreaded() {
            Ok(g) => g,
            Err(err) => {
                let _ = ready_tx.send(Err(err));
                return;
            }
        };

        let enumerator: IMMDeviceEnumerator =
            match unsafe { CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL) } {
                Ok(e) => e,
                Err(err) => {
                    let _ = ready_tx.send(Err(format!(
                        "failed to create IMMDeviceEnumerator: {err}"
                    )));
                    return;
                }
            };

        let device_changed = Arc::new(AtomicBool::new(false));
        let active_device_id = Arc::new(Mutex::new(None));
        let notifier: IMMNotificationClient = CaptureDeviceNotifier {
            device_changed: Arc::clone(&device_changed),
            active_device_id: Arc::clone(&active_device_id),
        }
        .into();
        let registered_notifier =
            unsafe { enumerator.RegisterEndpointNotificationCallback(&notifier) }.is_ok();

        let mut active = match open_default_capture(&enumerator) {
            Ok(cap) => {
                if let Ok(mut guard) = active_device_id.lock() {
                    *guard = cap.device_id.clone();
                }
                let _ = ready_tx.send(Ok(()));
                cap
            }
            Err(err) => {
                if registered_notifier {
                    unsafe {
                        let _ = enumerator.UnregisterEndpointNotificationCallback(&notifier);
                    }
                }
                let _ = ready_tx.send(Err(err));
                return;
            }
        };

        let mut pending_16k: Vec<f32> = Vec::with_capacity(PACKET_SAMPLES_16K * 4);

        'capture: while !stop_flag.load(Ordering::Acquire) {
            if let Some(ref ev) = active.event {
                let wait_res = unsafe { WaitForSingleObject(ev.0, 40) };
                if wait_res != WAIT_OBJECT_0 && stop_flag.load(Ordering::Acquire) {
                    break;
                }
            } else {
                thread::sleep(Duration::from_millis(10));
            }

            if stop_flag.load(Ordering::Acquire) {
                break;
            }

            let mut need_reopen = device_changed.swap(false, Ordering::AcqRel);
            if !need_reopen {
                match drain_wasapi_packets(&mut active, &mut pending_16k, &tx) {
                    Ok(true) => {}
                    Ok(false) => break 'capture, // Receiver dropped
                    Err(DrainError::DeviceInvalidated) => {
                        need_reopen = true;
                    }
                    Err(DrainError::Fatal(msg)) => {
                        let _ = tx.send(AudioFrameEvent::DeviceError(msg));
                        break 'capture;
                    }
                }
            }

            if need_reopen {
                // Flush any already-captured samples before switching endpoints.
                if !flush_pending_packets(&mut pending_16k, &tx, true) {
                    break 'capture;
                }
                drop(active);

                let mut reopened = None;
                let mut last_err = String::from("default microphone disconnected");
                for _ in 0..RECONNECT_MAX_ATTEMPTS {
                    if stop_flag.load(Ordering::Acquire) {
                        break 'capture;
                    }
                    device_changed.store(false, Ordering::Release);
                    match open_default_capture(&enumerator) {
                        Ok(cap) => {
                            reopened = Some(cap);
                            break;
                        }
                        Err(err) => {
                            last_err = err;
                            thread::sleep(Duration::from_millis(100));
                        }
                    }
                }

                match reopened {
                    Some(cap) => {
                        if let Ok(mut guard) = active_device_id.lock() {
                            *guard = cap.device_id.clone();
                        }
                        active = cap;
                    }
                    None => {
                        let _ = tx.send(AudioFrameEvent::DeviceError(format!(
                            "Microphone disconnected and no fallback capture device available: {last_err}"
                        )));
                        break 'capture;
                    }
                }
            }
        }

        let _ = flush_pending_packets(&mut pending_16k, &tx, true);
        let _ = tx.send(AudioFrameEvent::Ended);

        if registered_notifier {
            unsafe {
                let _ = enumerator.UnregisterEndpointNotificationCallback(&notifier);
            }
        }
    }

    enum DrainError {
        DeviceInvalidated,
        Fatal(String),
    }

    fn is_device_lost_error(err: &windows::core::Error) -> bool {
        let code = err.code();
        code == AUDCLNT_E_DEVICE_INVALIDATED
            || code == AUDCLNT_E_ENDPOINT_CREATE_FAILED
            || code == AUDCLNT_E_SERVICE_NOT_RUNNING
    }

    fn drain_wasapi_packets(
        active: &mut ActiveCapture,
        pending_16k: &mut Vec<f32>,
        tx: &Sender<AudioFrameEvent>,
    ) -> Result<bool, DrainError> {
        let frame_bytes = active.converter.format().bytes_per_frame();

        loop {
            let packet_frames = match unsafe { active.capture_client.GetNextPacketSize() } {
                Ok(n) => n,
                Err(err) if is_device_lost_error(&err) => {
                    return Err(DrainError::DeviceInvalidated);
                }
                Err(err) => {
                    return Err(DrainError::Fatal(format!(
                        "WASAPI GetNextPacketSize failed: {err}"
                    )));
                }
            };

            if packet_frames == 0 {
                break;
            }

            let mut data_ptr: *mut u8 = ptr::null_mut();
            let mut num_frames: u32 = 0;
            let mut flags: u32 = 0;

            if let Err(err) = unsafe {
                active.capture_client.GetBuffer(
                    &mut data_ptr,
                    &mut num_frames,
                    &mut flags,
                    None,
                    None,
                )
            } {
                if is_device_lost_error(&err) {
                    return Err(DrainError::DeviceInvalidated);
                }
                return Err(DrainError::Fatal(format!("WASAPI GetBuffer failed: {err}")));
            }

            let is_silent = (flags & (AUDCLNT_BUFFERFLAGS_SILENT.0 as u32)) != 0 || data_ptr.is_null();
            if is_silent {
                active
                    .converter
                    .push_silence_frames(num_frames as usize, pending_16k);
            } else {
                let byte_len = (num_frames as usize).saturating_mul(frame_bytes);
                let raw = unsafe { slice::from_raw_parts(data_ptr, byte_len) };
                active.converter.push_interleaved_bytes(raw, pending_16k);
            }

            if let Err(err) = unsafe { active.capture_client.ReleaseBuffer(num_frames) } {
                if is_device_lost_error(&err) {
                    return Err(DrainError::DeviceInvalidated);
                }
                return Err(DrainError::Fatal(format!(
                    "WASAPI ReleaseBuffer failed: {err}"
                )));
            }

            if !flush_pending_packets(pending_16k, tx, false) {
                return Ok(false);
            }
        }

        Ok(true)
    }

    fn flush_pending_packets(
        pending_16k: &mut Vec<f32>,
        tx: &Sender<AudioFrameEvent>,
        flush_partial: bool,
    ) -> bool {
        while pending_16k.len() >= PACKET_SAMPLES_16K {
            let packet: Vec<f32> = pending_16k.drain(..PACKET_SAMPLES_16K).collect();
            if tx.send(AudioFrameEvent::Pcm16k(packet)).is_err() {
                return false;
            }
        }
        if flush_partial && !pending_16k.is_empty() {
            let tail = std::mem::take(pending_16k);
            if tx.send(AudioFrameEvent::Pcm16k(tail)).is_err() {
                return false;
            }
        }
        true
    }

    fn initialize_polling_audio_client(
        audio_client: &IAudioClient,
        mix_ptr: *const WAVEFORMATEX,
    ) -> Result<(), String> {
        unsafe {
            audio_client.Initialize(
                AUDCLNT_SHAREMODE_SHARED,
                0,
                BUFFER_DURATION_100NS,
                0,
                mix_ptr,
                None,
            )
        }
        .map_err(|e| format!("WASAPI Initialize (polling mode) failed: {e}"))
    }

    fn read_device_id(device: &IMMDevice) -> Option<String> {
        unsafe {
            let pwstr = device.GetId().ok()?;
            let id = pwstr.to_string().ok();
            CoTaskMemFree(Some(pwstr.0 as *const c_void));
            id
        }
    }

    fn open_default_capture(enumerator: &IMMDeviceEnumerator) -> Result<ActiveCapture, String> {
        let device: IMMDevice = unsafe {
            enumerator
                .GetDefaultAudioEndpoint(eCapture, eConsole)
                .or_else(|_| enumerator.GetDefaultAudioEndpoint(eCapture, eCommunications))
        }
        .map_err(|e| format!("no default Windows microphone endpoint available: {e}"))?;

        let device_id = read_device_id(&device);

        let mut audio_client: IAudioClient = unsafe { device.Activate(CLSCTX_ALL, None) }
            .map_err(|e| format!("failed to activate WASAPI IAudioClient: {e}"))?;

        let mix_ptr = unsafe { audio_client.GetMixFormat() }
            .map_err(|e| format!("WASAPI GetMixFormat failed: {e}"))?;
        let _mix_guard = CoTaskMemGuard(mix_ptr);

        let format = unsafe { parse_waveformat(mix_ptr)? };
        let converter = Pcm16kConverter::new(format)?;

        // Prefer event-driven shared-mode capture for minimal CPU overhead and fast stop wakeup.
        let event_opt = match unsafe { CreateEventW(None, false, false, PCWSTR::null()) } {
            Ok(handle) if !handle.is_invalid() => {
                let init_res = unsafe {
                    audio_client.Initialize(
                        AUDCLNT_SHAREMODE_SHARED,
                        AUDCLNT_STREAMFLAGS_EVENTCALLBACK,
                        BUFFER_DURATION_100NS,
                        0,
                        mix_ptr,
                        None,
                    )
                };
                if init_res.is_ok() && unsafe { audio_client.SetEventHandle(handle) }.is_ok() {
                    Some(EventHandleGuard(handle))
                } else {
                    unsafe {
                        let _ = CloseHandle(handle);
                    }
                    if init_res.is_ok() {
                        // Event-mode Initialize succeeded before SetEventHandle failed:
                        // activate a fresh IAudioClient to avoid AUDCLNT_E_ALREADY_INITIALIZED.
                        audio_client = unsafe { device.Activate(CLSCTX_ALL, None) }.map_err(|e| {
                            format!(
                                "failed to re-activate WASAPI IAudioClient for polling fallback: {e}"
                            )
                        })?;
                    }
                    initialize_polling_audio_client(&audio_client, mix_ptr)?;
                    None
                }
            }
            _ => {
                initialize_polling_audio_client(&audio_client, mix_ptr)?;
                None
            }
        };

        let capture_client: IAudioCaptureClient = unsafe { audio_client.GetService() }
            .map_err(|e| format!("WASAPI GetService(IAudioCaptureClient) failed: {e}"))?;

        unsafe { audio_client.Start() }
            .map_err(|e| format!("WASAPI IAudioClient::Start failed: {e}"))?;

        Ok(ActiveCapture {
            device_id,
            audio_client,
            capture_client,
            converter,
            event: event_opt,
        })
    }

    unsafe fn parse_waveformat(mix_ptr: *const WAVEFORMATEX) -> Result<AudioInputFormat, String> {
        if mix_ptr.is_null() {
            return Err("WASAPI GetMixFormat returned null".to_string());
        }
        let wf = ptr::read_unaligned(mix_ptr);
        let sample_rate_hz = wf.nSamplesPerSec;
        let channels = wf.nChannels;
        let bits = wf.wBitsPerSample;
        let tag = u32::from(wf.wFormatTag);

        let encoding = if tag == WAVE_FORMAT_IEEE_FLOAT {
            if bits == 32 {
                SampleEncoding::Float32
            } else {
                return Err(format!("unsupported IEEE float bit depth: {bits}"));
            }
        } else if tag == WAVE_FORMAT_PCM {
            match bits {
                16 => SampleEncoding::Int16,
                32 => SampleEncoding::Int32,
                8 => SampleEncoding::UInt8,
                other => return Err(format!("unsupported PCM bit depth: {other}")),
            }
        } else if tag == WAVE_FORMAT_EXTENSIBLE {
            let ext = ptr::read_unaligned(mix_ptr as *const WAVEFORMATEXTENSIBLE);
            let sub = ext.SubFormat;
            if sub == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT && bits == 32 {
                SampleEncoding::Float32
            } else if sub == KSDATAFORMAT_SUBTYPE_PCM {
                match bits {
                    16 => SampleEncoding::Int16,
                    32 => SampleEncoding::Int32,
                    8 => SampleEncoding::UInt8,
                    other => {
                        return Err(format!("unsupported extensible PCM bit depth: {other}"));
                    }
                }
            } else {
                return Err(format!(
                    "unsupported WASAPI WAVEFORMATEXTENSIBLE SubFormat: {sub:?} ({bits}-bit)"
                ));
            }
        } else {
            return Err(format!(
                "unsupported WASAPI wave format tag: 0x{tag:04X} ({bits}-bit)"
            ));
        };

        Ok(AudioInputFormat {
            sample_rate_hz,
            channels,
            encoding,
        })
    }
}

