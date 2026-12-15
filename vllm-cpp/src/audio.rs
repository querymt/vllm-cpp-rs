use std::ffi::CStr;
use std::mem::{size_of, MaybeUninit};
use std::path::Path;
use std::ptr::{self, NonNull};

use vllm_cpp_sys as ffi;

use crate::abi::check_abi;
use crate::engine::{TranscriptionEngine, ENGINE_LOAD};
use crate::error::{invalid_configuration, status_result, Error};
use crate::params::{path_to_cstring, to_cstring, TranscriptionInput};

/// One native speaker interval, in seconds from the start of the audio.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpeakerSegment {
    /// Native speaker ID, normally zero-based.
    pub speaker: i32,
    /// Inclusive start time in seconds.
    pub start: f32,
    /// End time in seconds.
    pub end: f32,
}

/// One speaker-attributed utterance in native output order.
#[derive(Clone, Debug, PartialEq)]
pub struct SpeakerUtterance {
    /// Native speaker ID.
    pub speaker: i32,
    /// Text owned by this result, or `None` if native returned no text.
    pub text: Option<String>,
    /// Start time in seconds from the start of the audio.
    pub start: f32,
    /// End time in seconds from the start of the audio.
    pub end: f32,
    /// Native confidence score.
    pub confidence: f32,
}

/// An exclusive owner of a native speaker diarization engine.
#[derive(Debug)]
pub struct DiarizationEngine(NonNull<ffi::vllm_engine>);

impl DiarizationEngine {
    /// Loads a local diarization GGUF using the linked library's capabilities.
    ///
    /// # Errors
    /// Returns an error for an ABI mismatch, invalid path, failed load, or
    /// a library built without diarization.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, Error> {
        check_abi()?;
        let path = path_to_cstring(path.as_ref(), "diarization model path")?;
        let _guard = ENGINE_LOAD
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // SAFETY: ABI matched and the terminated path lives through the call.
        NonNull::new(unsafe { ffi::vllm_diarization_load(path.as_ptr()) })
            .map(Self)
            .ok_or_else(|| Error::ModelLoad {
                // SAFETY: copy the thread-local diagnostic before another native call.
                message: unsafe { CStr::from_ptr(ffi::vllm_last_error()) }
                    .to_string_lossy()
                    .into_owned(),
            })
    }

    /// Segments a native-supported WAV path or nonempty mono 16 kHz PCM.
    /// Preserves the native order; a successful empty result has no segments.
    ///
    /// # Errors
    /// Returns an error for invalid input, native failure, or invalid output.
    pub fn diarize(&mut self, input: TranscriptionInput<'_>) -> Result<Vec<SpeakerSegment>, Error> {
        let mut out = MaybeUninit::uninit();
        let status = match input {
            TranscriptionInput::WavFile(path) => {
                let path = path_to_cstring(path, "diarization WAV path")?;
                // SAFETY: the handle is exclusively borrowed, the path lives through the call,
                // and the output pointer is writable.
                unsafe { ffi::vllm_diarize_path(self.0.as_ptr(), path.as_ptr(), out.as_mut_ptr()) }
            }
            TranscriptionInput::Pcm {
                samples,
                sample_rate,
            } => {
                let count = pcm_count(samples.len(), sample_rate)?;
                // SAFETY: the handle is exclusively borrowed, samples cover count,
                // and the output pointer is writable.
                unsafe {
                    ffi::vllm_diarize_pcm(
                        self.0.as_ptr(),
                        samples.as_ptr(),
                        count,
                        16_000,
                        out.as_mut_ptr(),
                    )
                }
            }
        };
        status_result(status)?;
        // SAFETY: native success initializes the owned result.
        let mut out = unsafe { out.assume_init() };
        let guard = NativeDiarization(&mut out);
        guard.copy_segments()
    }
}

impl TranscriptionEngine {
    /// Runs native speaker-attributed transcription with a distinct diarizer.
    ///
    /// At this pin, an uninitialized joint ASR context can yield successful empty
    /// output, indistinguishable from genuine emptiness. This method preserves
    /// that native result; positive speaker attribution is not verified.
    ///
    /// # Errors
    /// Returns an error for invalid input, native failure, or invalid output.
    pub fn transcribe_and_diarize(
        &mut self,
        diarizer: &mut DiarizationEngine,
        input: TranscriptionInput<'_>,
    ) -> Result<Vec<SpeakerUtterance>, Error> {
        let asr = self.raw_mut();
        let diar = diarizer.0.as_ptr();
        let mut out = MaybeUninit::uninit();
        let status = match input {
            TranscriptionInput::WavFile(path) => {
                let path = path_to_cstring(path, "attributed transcription WAV path")?;
                // SAFETY: both distinct handles are exclusively borrowed; the path
                // lives through the blocking call and the output is writable.
                unsafe {
                    ffi::vllm_transcribe_and_diarize(asr, diar, path.as_ptr(), out.as_mut_ptr())
                }
            }
            TranscriptionInput::Pcm {
                samples,
                sample_rate,
            } => {
                let count = pcm_count(samples.len(), sample_rate)?;
                // SAFETY: both distinct handles are exclusively borrowed, the PCM
                // is valid for count elements, and the output is writable.
                unsafe {
                    ffi::vllm_transcribe_and_diarize_pcm(
                        asr,
                        diar,
                        samples.as_ptr(),
                        count,
                        16_000,
                        out.as_mut_ptr(),
                    )
                }
            }
        };
        status_result(status)?;
        // SAFETY: native success initializes the owned output.
        let mut out = unsafe { out.assume_init() };
        let guard = NativeUtterances(&mut out);
        guard.copy_utterances()
    }
}

struct NativeUtterances<'a>(&'a mut ffi::vllm_sas_result);

impl NativeUtterances<'_> {
    fn copy_utterances(&self) -> Result<Vec<SpeakerUtterance>, Error> {
        let count = output_count(i64::from(self.0.n_utterances), "speaker utterances")?;
        // SAFETY: the native result guard owns the array and nested strings.
        let utterances = unsafe { output_slice(self.0.utterances, count, "speaker utterances")? };
        utterances
            .iter()
            .map(|u| {
                let text = if u.text.is_null() {
                    None
                } else {
                    // SAFETY: each non-null string is NUL-terminated and lives with the result.
                    Some(
                        unsafe { CStr::from_ptr(u.text) }
                            .to_str()
                            .map_err(|_| Error::InvalidUtf8 {
                                field: "speaker utterance text",
                            })?
                            .to_owned(),
                    )
                };
                Ok(SpeakerUtterance {
                    speaker: u.speaker,
                    text,
                    start: u.start,
                    end: u.end,
                    confidence: u.conf,
                })
            })
            .collect()
    }
}

impl Drop for NativeUtterances<'_> {
    fn drop(&mut self) {
        // The native destructor walks the array before freeing it. A null array
        // contains no nested allocations to visit, even with an invalid count.
        if self.0.utterances.is_null() {
            self.0.n_utterances = 0;
        }
        // SAFETY: the guard owns the native array and all its nested strings.
        unsafe { ffi::vllm_sas_result_free(self.0) };
    }
}

impl Drop for DiarizationEngine {
    fn drop(&mut self) {
        // SAFETY: this is the unique owner returned by vllm_diarization_load.
        unsafe { ffi::vllm_engine_free(self.0.as_ptr()) };
    }
}

fn pcm_count(len: usize, sample_rate: u32) -> Result<i64, Error> {
    if len == 0 || sample_rate != 16_000 {
        return Err(invalid_configuration(
            "diarization PCM must be nonempty mono 16 kHz audio",
        ));
    }
    // The pinned implementation narrows the C ABI's i64 count to int.
    i32::try_from(len)
        .map(i64::from)
        .map_err(|_| invalid_configuration("diarization PCM length exceeds the native i32 limit"))
}

struct NativeDiarization<'a>(&'a mut ffi::vllm_diarization);

impl NativeDiarization<'_> {
    fn copy_segments(&self) -> Result<Vec<SpeakerSegment>, Error> {
        let count = output_count(i64::from(self.0.n_segments), "speaker segments")?;
        // SAFETY: the guard holds the native allocation for its reported count.
        let segments = unsafe { output_slice(self.0.segments, count, "speaker segments")? };
        Ok(segments
            .iter()
            .map(|s| SpeakerSegment {
                speaker: s.speaker,
                start: s.start,
                end: s.end,
            })
            .collect())
    }
}

impl Drop for NativeDiarization<'_> {
    fn drop(&mut self) {
        // SAFETY: the guard owns the result and releases it once.
        unsafe { ffi::vllm_diarization_free(self.0) };
    }
}

/// Device requested or resolved by a native speech engine.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SpeechDevice {
    /// Use the native CPU implementation.
    #[default]
    Cpu,
    /// Request the accelerator resolved by the linked library.
    Accelerator,
}

/// Local checkpoint selection for a speech engine.
#[derive(Clone, Copy, Debug)]
pub struct SpeechModelParams<'a> {
    /// Root of the native checkpoint set.
    pub path: &'a Path,
    /// Registered native family, or `None` for detection from the artifact.
    pub family: Option<&'a str>,
    /// Device to request. Check the engine's resolved device after loading.
    pub device: SpeechDevice,
}

impl<'a> SpeechModelParams<'a> {
    /// Selects a local checkpoint with native defaults (automatic family, CPU).
    #[must_use]
    pub fn new(path: &'a Path) -> Self {
        Self {
            path,
            family: None,
            device: SpeechDevice::Cpu,
        }
    }
}

/// Inputs to one blocking synthesis. Defaults select the family's own controls.
#[derive(Clone, Copy, Debug, Default)]
pub struct SpeechParams<'a> {
    /// Text for speech families.
    pub text: Option<&'a str>,
    /// Optional language for speech families.
    pub language: Option<&'a str>,
    /// Reference clip as mono float PCM in `[-1, 1)`, and its rate in Hz.
    pub reference: Option<(&'a [f32], u32)>,
    /// Lyrics for music families.
    pub lyrics: Option<&'a str>,
    /// Music description, separate from the lyrics.
    pub description: Option<&'a str>,
    /// Duration in seconds; nonpositive values select the family default.
    pub audio_duration_s: f64,
    /// Denoising steps; nonpositive values select the family default.
    pub num_inference_steps: i32,
    /// `None` selects the family default. `Some(0.0)` is explicit zero guidance.
    pub guidance_scale: Option<f64>,
    /// Native random seed (zero selects the family default).
    pub seed: i64,
}

/// Owned audio from the native synthesizer, independent of the engine.
#[derive(Clone, Debug, PartialEq)]
pub struct SpeechResult {
    /// Channel-major samples, with `samples_per_channel` per channel.
    pub samples: Vec<f32>,
    /// Number of samples in each channel.
    pub samples_per_channel: usize,
    /// Native sample rate in Hz.
    pub sample_rate: u32,
    /// Number of channels.
    pub channels: u32,
    /// Exact binary RIFF/WAVE payload from native code.
    pub wav: Vec<u8>,
}

/// An exclusive owner of a native synthesis engine.
#[derive(Debug)]
pub struct SpeechEngine {
    raw: NonNull<ffi::vllm_speech_engine>,
    family: String,
    sample_rate: u32,
    requires_reference_audio: bool,
    device: SpeechDevice,
}

impl SpeechEngine {
    /// Loads a synthesis checkpoint and reads its resolved capabilities.
    ///
    /// # Errors
    /// Returns an error for an ABI mismatch, invalid inputs, native load refusal,
    /// or invalid capability metadata.
    pub fn load(params: &SpeechModelParams<'_>) -> Result<Self, Error> {
        check_abi()?;
        let path = path_to_cstring(params.path, "speech model path")?;
        let family = params
            .family
            .map(|s| to_cstring(s, "speech family"))
            .transpose()?;
        // SAFETY: the ABI matched before the by-value call.
        let mut raw = unsafe { ffi::vllm_speech_model_params_default() };
        raw.path = path.as_ptr();
        raw.family = family.as_ref().map_or(ptr::null(), |s| s.as_ptr());
        raw.device = i32::from(params.device == SpeechDevice::Accelerator);
        let mut out = ptr::null_mut();
        {
            let _guard = ENGINE_LOAD
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            // SAFETY: the inputs are live, and out is writable.
            status_result(unsafe { ffi::vllm_speech_engine_load(&raw const raw, &raw mut out) })?;
        }
        let mut engine = Self {
            raw: NonNull::new(out).ok_or_else(|| bad_output("speech engine", "null handle"))?,
            family: String::new(),
            sample_rate: 0,
            requires_reference_audio: false,
            device: SpeechDevice::Cpu,
        };
        engine.read_capabilities()?;
        Ok(engine)
    }

    fn read_capabilities(&mut self) -> Result<(), Error> {
        // SAFETY: this owns the live handle and no other call can mutate it.
        let (family, sample_rate, reference, device) = unsafe {
            let handle = self.raw.as_ptr();
            (
                ffi::vllm_speech_engine_family(handle),
                ffi::vllm_speech_engine_sample_rate(handle),
                ffi::vllm_speech_engine_requires_reference_audio(handle),
                ffi::vllm_speech_engine_device(handle),
            )
        };
        if family.is_null() {
            return Err(bad_output("speech family", "null name"));
        }
        // SAFETY: the native name is NUL-terminated and lives with the handle.
        unsafe { CStr::from_ptr(family) }
            .to_str()
            .map_err(|_| Error::InvalidUtf8 {
                field: "speech family",
            })?
            .clone_into(&mut self.family);
        self.sample_rate = positive(sample_rate, "speech sample rate")?;
        self.requires_reference_audio = match reference {
            0 => false,
            1 => true,
            _ => {
                return Err(bad_output(
                    "speech reference requirement",
                    "invalid boolean",
                ))
            }
        };
        self.device = match device {
            0 => SpeechDevice::Cpu,
            1 => SpeechDevice::Accelerator,
            _ => return Err(bad_output("speech device", "unknown device")),
        };
        Ok(())
    }

    /// Returns the resolved native family name.
    #[must_use]
    pub fn family(&self) -> &str {
        &self.family
    }

    /// Returns the native output rate in Hz.
    #[must_use]
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Returns whether the native family requires a reference clip.
    #[must_use]
    pub fn requires_reference_audio(&self) -> bool {
        self.requires_reference_audio
    }

    /// Returns the device actually granted by the native loader.
    #[must_use]
    pub fn device(&self) -> SpeechDevice {
        self.device
    }

    /// Runs one native synthesis and returns owned samples and WAV bytes.
    ///
    /// # Errors
    /// Returns an error for unrepresentable inputs, native refusal (including
    /// missing required reference audio), failed inference, or malformed output.
    pub fn synthesize(&mut self, params: &SpeechParams<'_>) -> Result<SpeechResult, Error> {
        let strings = SpeechStrings::new(params)?;
        let raw = strings.native_params(params)?;
        let mut out = MaybeUninit::uninit();
        // SAFETY: the strings and reference slice live through the call, the handle
        // is exclusively borrowed, and out is writable.
        status_result(unsafe {
            ffi::vllm_synthesize(self.raw.as_ptr(), &raw const raw, out.as_mut_ptr())
        })?;
        // SAFETY: native success initializes the owned result; failures leave it empty.
        let mut out = unsafe { out.assume_init() };
        let guard = NativeSpeech(&mut out);
        guard.copy_audio()
    }
}

impl Drop for SpeechEngine {
    fn drop(&mut self) {
        // SAFETY: this is the unique owner returned by vllm_speech_engine_load.
        unsafe { ffi::vllm_speech_engine_free(self.raw.as_ptr()) };
    }
}

struct SpeechStrings([Option<std::ffi::CString>; 4]);

impl SpeechStrings {
    fn new(params: &SpeechParams<'_>) -> Result<Self, Error> {
        let encode = |value: Option<&str>, field| value.map(|s| to_cstring(s, field)).transpose();
        Ok(Self([
            encode(params.text, "speech text")?,
            encode(params.language, "speech language")?,
            encode(params.lyrics, "speech lyrics")?,
            encode(params.description, "speech description")?,
        ]))
    }

    fn native_params(&self, params: &SpeechParams<'_>) -> Result<ffi::vllm_speech_params, Error> {
        check_abi()?;
        // SAFETY: ABI matched before the by-value call.
        let mut raw = unsafe { ffi::vllm_speech_params_default() };
        let [text, language, lyrics, description] = self
            .0
            .each_ref()
            .map(|s| s.as_ref().map_or(ptr::null(), |s| s.as_ptr()));
        raw.text = text;
        raw.language = language;
        raw.lyrics = lyrics;
        raw.description = description;
        if let Some((samples, rate)) = params.reference {
            raw.reference_audio = samples.as_ptr();
            raw.n_reference_audio = i64::try_from(samples.len())
                .map_err(|_| invalid_configuration("reference clip length exceeds i64"))?;
            raw.reference_sample_rate = i32::try_from(rate)
                .map_err(|_| invalid_configuration("reference sample rate exceeds i32"))?;
        }
        raw.audio_duration_s = params.audio_duration_s;
        raw.num_inference_steps = params.num_inference_steps;
        if let Some(guidance) = params.guidance_scale {
            raw.has_guidance_scale = 1;
            raw.guidance_scale = guidance;
        }
        raw.seed = params.seed;
        Ok(raw)
    }
}

struct NativeSpeech<'a>(&'a mut ffi::vllm_speech_result);

impl NativeSpeech<'_> {
    fn copy_audio(&self) -> Result<SpeechResult, Error> {
        let raw = &self.0;
        let channels = positive(raw.channels, "speech channels")?;
        let sample_rate = positive(raw.sample_rate, "speech sample rate")?;
        let samples_per_channel = output_count(raw.n_samples, "speech samples per channel")?;
        let n_samples = samples_per_channel
            .checked_mul(channels as usize)
            .ok_or_else(|| bad_output("speech samples", "count overflow"))?;
        let n_wav = output_count(raw.n_wav, "speech WAV")?;
        // SAFETY: the guard retains both native allocations for the reported lengths.
        let (samples, wav) = unsafe {
            (
                output_slice(raw.samples, n_samples, "speech samples")?,
                output_slice(raw.wav.cast::<u8>(), n_wav, "speech WAV")?,
            )
        };
        Ok(SpeechResult {
            samples: samples.to_vec(),
            samples_per_channel,
            sample_rate,
            channels,
            wav: wav.to_vec(),
        })
    }
}

impl Drop for NativeSpeech<'_> {
    fn drop(&mut self) {
        // SAFETY: the guard owns both native allocations and releases them once.
        unsafe { ffi::vllm_speech_result_free(self.0) };
    }
}

fn positive(value: i32, field: &'static str) -> Result<u32, Error> {
    u32::try_from(value)
        .ok()
        .filter(|n| *n != 0)
        .ok_or_else(|| bad_output(field, "expected a positive value"))
}

fn output_count(value: i64, field: &'static str) -> Result<usize, Error> {
    usize::try_from(value).map_err(|_| bad_output(field, "invalid count"))
}

// # Safety
// For nonzero lengths, the caller must keep an allocation comprising
// at least `count` initialized elements live and immutable for the returned borrow.
unsafe fn output_slice<'a, T>(
    pointer: *const T,
    count: usize,
    field: &'static str,
) -> Result<&'a [T], Error> {
    if count == 0 {
        return Ok(&[]);
    }
    if count
        .checked_mul(size_of::<T>())
        .is_none_or(|bytes| bytes > isize::MAX as usize)
    {
        return Err(bad_output(field, "byte length overflow"));
    }
    if pointer.is_null() || !pointer.is_aligned() {
        return Err(bad_output(
            field,
            "null or misaligned buffer with nonzero count",
        ));
    }
    // SAFETY: checked slice representation; allocation size and lifetime are the caller's contract.
    Ok(unsafe { std::slice::from_raw_parts(pointer, count) })
}

fn bad_output(field: &'static str, message: &'static str) -> Error {
    Error::InvalidNativeOutput { field, message }
}

#[cfg(test)]
mod tests;
