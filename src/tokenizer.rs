//! Byte-level BPE tokenizer built from GGUF `tokenizer.ggml.*` metadata (gpt2 model,
//! qwen35/hy_v4 pre-tokenizers) or from a Hugging Face `tokenizer.json` (Tekken /
//! Clipstral / Olmicro).

use anyhow::{Context, Result, bail};
use fancy_regex::Regex;
use lm_loader::Gguf;
use std::collections::HashMap;
use std::path::Path;

const QWEN35_PRE: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// GPT-NeoX / OLMo pre-tokenizer regex, used when a `tokenizer.json` does not carry one.
const OLMO_PRE: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

// Transcribed from llama.cpp `src/llama-vocab.cpp`, `LLAMA_VOCAB_PRE_TYPE_HY_V4`
// (shared with deepseek3-llm / hunyuan-dense / joyai-llm). llama.cpp applies these
// three expressions in order, splitting the pieces produced by the previous one.
// 1) numbers in groups of up to three digits,
// 2) CJK runs (literal ranges, unlike the \p{...} expressions),
// 3) letters with an optional leading punctuation/non-letter, punctuation, newlines,
//    whitespace runs.
const HY_V4_DIGITS: &str = r"\p{N}{1,3}";
const HY_V4_CJK: &str = r"[一-龥぀-ゟ゠-ヿ]+";
const HY_V4_MAIN: &str = r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]\^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"##;
// Transcribed from the model's tokenizer.json (llama.cpp `LLAMA_VOCAB_PRE_TYPE_INKLING2`):
// GPT-2-style word splitting with case classes and 1..3-digit number groups.
const INKLING2_PRE: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

pub struct Tokenizer {
    tokens: Vec<String>,
    vocab: HashMap<String, u32>,
    merges: HashMap<(u32, u32), (u32, u32)>,
    /// Special (control / user-defined) tokens, longest first, matched verbatim.
    specials: Vec<(String, u32)>,
    is_special: Vec<bool>,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
    /// Pre-tokenizer expressions, applied in order (llama.cpp semantics).
    pre: Vec<Regex>,
    /// GPT-2 BPE with `ignore_merges`: a pre-token present verbatim in the vocab is
    /// emitted as one token instead of being split into byte symbols and merged.
    ignore_merges: bool,
    pub eos: u32,
    /// Special ids the model wraps around one sequence (HF post-processor template,
    /// e.g. `<s> ... </s>`); empty for GGUF tokenizers.
    prefix_ids: Vec<u32>,
    suffix_ids: Vec<u32>,
}

fn bytes_to_unicode() -> [char; 256] {
    let mut map = ['\0'; 256];
    let mut n = 0u32;
    for b in 0..256u32 {
        let printable = (b'!' as u32..=b'~' as u32).contains(&b)
            || (0xA1..=0xAC).contains(&b)
            || (0xAE..=0xFF).contains(&b);
        map[b as usize] = if printable {
            char::from_u32(b).unwrap()
        } else {
            n += 1;
            char::from_u32(255 + n).unwrap()
        };
    }
    map
}

/// The `Split` regex of an HF pre-tokenizer chain (`Sequence[Split, ByteLevel]` or a bare
/// `Split`), as used by byte-level BPE models.
fn hf_split_regex(pre: &serde_json::Value) -> Result<String> {
    let mut parts: Vec<&serde_json::Value> = Vec::new();
    match pre["type"].as_str() {
        Some("Sequence") => parts.extend(
            pre["pretokenizers"]
                .as_array()
                .context("pre_tokenizer sequence")?,
        ),
        Some(_) => parts.push(pre),
        None => bail!("missing pre_tokenizer"),
    }
    let mut regex = None;
    for p in parts {
        match p["type"].as_str() {
            Some("Split") => {
                if p["behavior"].as_str().unwrap_or("Isolated") != "Isolated" {
                    bail!("only isolated Split pre-tokenizers are supported");
                }
                regex = Some(
                    p["pattern"]["Regex"]
                        .as_str()
                        .context("Split regex pattern")?
                        .to_owned(),
                );
            }
            Some("ByteLevel") => {
                if p["add_prefix_space"].as_bool().unwrap_or(false) {
                    bail!("ByteLevel add_prefix_space is not supported");
                }
            }
            other => bail!("unsupported pre-tokenizer {other:?}"),
        }
    }
    regex.context("pre-tokenizer has no Split regex")
}

/// Prefix/suffix special ids from a `TemplateProcessing` post-processor's single-sequence
/// template (e.g. `<s> A </s>`).
fn hf_sequence_specials(post: &serde_json::Value) -> (Vec<u32>, Vec<u32>) {
    let Some(single) = post["single"].as_array() else {
        return (Vec::new(), Vec::new());
    };
    let resolve = |entry: &serde_json::Value| -> Vec<u32> {
        let Some(name) = entry["SpecialToken"]["id"].as_str() else {
            return Vec::new();
        };
        post["special_tokens"][name]["ids"]
            .as_array()
            .map(|ids| {
                ids.iter()
                    .filter_map(|v| v.as_u64().map(|i| i as u32))
                    .collect()
            })
            .unwrap_or_default()
    };
    let (mut prefix, mut suffix) = (Vec::new(), Vec::new());
    let mut seen_seq = false;
    for entry in single {
        if entry.get("Sequence").is_some() {
            seen_seq = true;
            continue;
        }
        let ids = resolve(entry);
        if seen_seq {
            suffix.extend(ids);
        } else {
            prefix.extend(ids);
        }
    }
    (prefix, suffix)
}

impl Tokenizer {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let model = g.meta_str("tokenizer.ggml.model")?;
        if model != "gpt2" {
            bail!("unsupported tokenizer model {model}");
        }
        let pre = g.meta_str("tokenizer.ggml.pre").unwrap_or("default");
        // inkling2 and qwen4 use a GPT-2-style BPE whose merges are skipped when a
        // pre-tokenized piece is already a vocab token.
        let ignore_merges = pre == "inkling2" || pre == "qwen4";
        // Hy4 (hy_v4) uses the deepseek3/hunyuan-dense regex set from llama.cpp.
        // Its BPE does not use `ignore_merges`, matching our default.
        let pre_patterns: &[&str] = if pre == "hy_v4" {
            &[HY_V4_DIGITS, HY_V4_CJK, HY_V4_MAIN]
        } else if pre == "inkling2" {
            &[INKLING2_PRE]
        } else {
            if pre != "qwen35" && pre != "qwen2" && !ignore_merges {
                eprintln!("warning: pre-tokenizer {pre:?} not recognized, using qwen35 regex");
            }
            &[QWEN35_PRE]
        };
        let pre_regexes = pre_patterns
            .iter()
            .map(|p| Regex::new(p).context("invalid pre-tokenizer regex"))
            .collect::<Result<Vec<_>>>()?;
        let tokens: Vec<String> = g
            .meta_array("tokenizer.ggml.tokens")?
            .iter()
            .map(|v| v.as_str().map(str::to_owned).context("token not a string"))
            .collect::<Result<_>>()?;
        let types: Vec<u64> = g
            .meta_array("tokenizer.ggml.token_type")?
            .iter()
            .map(|v| v.as_u64().unwrap_or(1))
            .collect();
        let vocab: HashMap<String, u32> = tokens
            .iter()
            .enumerate()
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        let mut merges = HashMap::new();
        for (rank, m) in g.meta_array("tokenizer.ggml.merges")?.iter().enumerate() {
            let m = m.as_str().context("merge not a string")?;
            let (a, b) = m.split_once(' ').context("bad merge")?;
            let (Some(&ia), Some(&ib), Some(&im)) =
                (vocab.get(a), vocab.get(b), vocab.get(&format!("{a}{b}")))
            else {
                continue;
            };
            merges.entry((ia, ib)).or_insert((rank as u32, im));
        }
        let is_special: Vec<bool> = types.iter().map(|&t| t == 3 || t == 4).collect();
        let mut specials: Vec<(String, u32)> = tokens
            .iter()
            .enumerate()
            .filter(|(i, t)| is_special[*i] && !t.is_empty())
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        let byte_to_char = bytes_to_unicode();
        let char_to_byte = byte_to_char
            .iter()
            .enumerate()
            .map(|(b, &c)| (c, b as u8))
            .collect();
        let eos = g.meta_u64("tokenizer.ggml.eos_token_id")? as u32;
        Ok(Self {
            tokens,
            vocab,
            merges,
            specials,
            is_special,
            byte_to_char,
            char_to_byte,
            pre: pre_regexes,
            ignore_merges,
            eos,
            prefix_ids: Vec::new(),
            suffix_ids: Vec::new(),
        })
    }

    /// Load a Hugging Face `tokenizer.json` (byte-level BPE, e.g. Tekken). Supports a
    /// `Split` regex pre-tokenizer followed by `ByteLevel`, the layout Clipstral ships.
    pub fn from_hf_json(path: &std::path::Path) -> Result<Self> {
        let raw = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        let json: serde_json::Value =
            serde_json::from_slice(&raw).context("parsing tokenizer.json")?;
        let model = &json["model"];
        if model["type"].as_str() != Some("BPE") {
            bail!("unsupported tokenizer.json model type {:?}", model["type"]);
        }
        if json["normalizer"].is_object() {
            bail!("tokenizer.json normalizers are not supported");
        }

        let pre = hf_split_regex(&json["pre_tokenizer"])?;
        let vocab_json = model["vocab"]
            .as_object()
            .context("tokenizer.json model.vocab")?;
        let vocab: HashMap<String, u32> = vocab_json
            .iter()
            .map(|(k, v)| {
                let id = v.as_u64().context("vocab id")? as u32;
                Ok((k.clone(), id))
            })
            .collect::<Result<_>>()?;
        let mut merges = HashMap::new();
        let merge_list = model["merges"]
            .as_array()
            .context("tokenizer.json merges")?;
        for (rank, m) in merge_list.iter().enumerate() {
            let (a, b) = match m {
                serde_json::Value::String(s) => s.split_once(' ').context("bad merge")?,
                serde_json::Value::Array(p) if p.len() == 2 => (
                    p[0].as_str().context("merge part")?,
                    p[1].as_str().context("merge part")?,
                ),
                _ => bail!("bad merge entry {m}"),
            };
            let (Some(&ia), Some(&ib), Some(&im)) =
                (vocab.get(a), vocab.get(b), vocab.get(&format!("{a}{b}")))
            else {
                continue;
            };
            merges.entry((ia, ib)).or_insert((rank as u32, im));
        }

        let added = json["added_tokens"]
            .as_array()
            .map_or(&[][..], Vec::as_slice);
        let max_id = added
            .iter()
            .filter_map(|a| a["id"].as_u64())
            .chain(vocab.values().map(|&i| i as u64))
            .max()
            .context("empty vocabulary")? as usize;
        let mut tokens = vec![String::new(); max_id + 1];
        for (s, &i) in &vocab {
            tokens[i as usize] = s.clone();
        }
        let mut is_special = vec![false; max_id + 1];
        let mut specials = Vec::new();
        for a in added {
            let (Some(id), Some(content)) = (a["id"].as_u64(), a["content"].as_str()) else {
                continue;
            };
            tokens[id as usize] = content.to_owned();
            if a["special"].as_bool().unwrap_or(false) {
                is_special[id as usize] = true;
                specials.push((content.to_owned(), id as u32));
            }
        }
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        let byte_to_char = bytes_to_unicode();
        let char_to_byte = byte_to_char
            .iter()
            .enumerate()
            .map(|(b, &c)| (c, b as u8))
            .collect();
        let (prefix_ids, suffix_ids) = hf_sequence_specials(&json["post_processor"]);
        let eos = suffix_ids.last().copied().unwrap_or(2);
        Ok(Self {
            tokens,
            vocab,
            merges,
            specials,
            is_special,
            byte_to_char,
            char_to_byte,
            pre: vec![Regex::new(&pre)?],
            ignore_merges: model["ignore_merges"].as_bool().unwrap_or(false),
            eos,
            prefix_ids,
            suffix_ids,
        })
    }

    /// Encode one sequence with the model's special prefix/suffix tokens (`<s>` ... `</s>`).

    /// Build from a HuggingFace `tokenizer.json` (byte-level BPE). `eos` comes from the
    /// checkpoint's `config.json`, which is the only place these base models declare it.
    pub fn from_hf_json_with_eos(path: impl AsRef<Path>, eos: u32) -> Result<Self> {
        let text = std::fs::read_to_string(path.as_ref())
            .with_context(|| format!("reading {}", path.as_ref().display()))?;
        Self::from_hf_json_str(&text, eos)
    }

    pub fn from_hf_json_str(text: &str, eos: u32) -> Result<Self> {
        let v: serde_json::Value = serde_json::from_str(text).context("parsing tokenizer.json")?;
        let model = v.get("model").context("tokenizer.json: no model")?;
        let vocab_json = model
            .get("vocab")
            .and_then(|x| x.as_object())
            .context("tokenizer.json: no model.vocab")?;
        let added: Vec<(String, u64, bool)> = v
            .get("added_tokens")
            .and_then(|x| x.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|t| {
                        Some((
                            t.get("content")?.as_str()?.to_owned(),
                            t.get("id")?.as_u64()?,
                            t.get("special").and_then(|s| s.as_bool()).unwrap_or(false),
                        ))
                    })
                    .collect()
            })
            .unwrap_or_default();
        let max_id = vocab_json
            .values()
            .filter_map(|x| x.as_u64())
            .chain(added.iter().map(|(_, id, _)| *id))
            .max()
            .context("tokenizer.json: empty vocabulary")?;
        let n = usize::try_from(max_id + 1).context("tokenizer.json: vocabulary too large")?;
        let mut tokens = vec![String::new(); n];
        for (tok, id) in vocab_json {
            if let Some(id) = id.as_u64() {
                tokens[id as usize] = tok.clone();
            }
        }
        let mut is_special = vec![false; n];
        for (content, id, _) in &added {
            tokens[*id as usize] = content.clone();
            is_special[*id as usize] = true;
        }
        let vocab: HashMap<String, u32> = tokens
            .iter()
            .enumerate()
            .filter(|(_, t)| !t.is_empty())
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        let mut merges = HashMap::new();
        if let Some(list) = model.get("merges").and_then(|x| x.as_array()) {
            for (rank, m) in list.iter().enumerate() {
                let (a, b) = match m {
                    serde_json::Value::String(s) => s.split_once(' ').context("bad merge")?,
                    serde_json::Value::Array(pair) if pair.len() == 2 => (
                        pair[0].as_str().context("merge not a string")?,
                        pair[1].as_str().context("merge not a string")?,
                    ),
                    _ => bail!("tokenizer.json: unsupported merge entry {m:?}"),
                };
                let joined = format!("{a}{b}");
                if let (Some(&ia), Some(&ib), Some(&im)) =
                    (vocab.get(a), vocab.get(b), vocab.get(&joined))
                {
                    merges.entry((ia, ib)).or_insert((rank as u32, im));
                }
            }
        }
        let mut specials: Vec<(String, u32)> = added
            .iter()
            .filter(|(content, _, _)| !content.is_empty())
            .map(|(content, id, _)| (content.clone(), *id as u32))
            .collect();
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        let ignore_merges = model
            .get("ignore_merges")
            .and_then(|x| x.as_bool())
            .unwrap_or(false);
        let pre_src = v
            .pointer("/pre_tokenizer/pretokenizers/0/pattern/Regex")
            .and_then(|x| x.as_str())
            .unwrap_or(OLMO_PRE);
        let byte_to_char = bytes_to_unicode();
        let char_to_byte = byte_to_char
            .iter()
            .enumerate()
            .map(|(b, &c)| (c, b as u8))
            .collect();
        Ok(Self {
            tokens,
            vocab,
            merges,
            specials,
            is_special,
            byte_to_char,
            char_to_byte,
            pre: vec![
                Regex::new(pre_src).context("tokenizer.json: bad pre-tokenizer regex")?,
            ],
            ignore_merges,
            eos,
            prefix_ids: Vec::new(),
            suffix_ids: Vec::new(),
        })
    }

    /// Encode one sequence with the model's special prefix/suffix tokens (`<s>` ... `</s>`).
    pub fn encode_sequence(&self, text: &str) -> Result<Vec<u32>> {
        let mut ids = self.prefix_ids.clone();
        ids.extend(self.encode(text)?);
        ids.extend_from_slice(&self.suffix_ids);
        Ok(ids)
    }

    pub fn token_id(&self, s: &str) -> Option<u32> {
        self.vocab.get(s).copied()
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            // Earliest special-token occurrence (longest wins at equal positions).
            let mut best: Option<(usize, &str, u32)> = None;
            for (s, id) in &self.specials {
                if let Some(p) = rest.find(s.as_str())
                    && best.is_none_or(|(bp, bs, _)| p < bp || (p == bp && s.len() > bs.len()))
                {
                    best = Some((p, s, *id));
                }
            }
            let (plain, special) = match best {
                Some((p, s, id)) => (&rest[..p], Some((s.len(), id))),
                None => (rest, None),
            };
            self.encode_plain(plain, &mut out)?;
            match special {
                Some((len, id)) => {
                    out.push(id);
                    rest = &rest[plain.len() + len..];
                }
                None => break,
            }
        }
        Ok(out)
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) -> Result<()> {
        // llama.cpp applies every pre-tokenizer expression in order, further splitting
        // the pieces produced by the previous one (unmatched gaps are kept as pieces).
        let mut pieces = vec![text];
        for re in &self.pre {
            let mut split = Vec::new();
            for piece in pieces {
                let mut last = 0;
                for m in re.find_iter(piece) {
                    let m = m?;
                    if m.start() > last {
                        split.push(&piece[last..m.start()]);
                    }
                    split.push(&piece[m.start()..m.end()]);
                    last = m.end();
                }
                if last < piece.len() {
                    split.push(&piece[last..]);
                }
            }
            pieces = split;
        }
        for piece in pieces {
            // Byte-level pieces are matched against the vocab after the byte-to-unicode
            // mapping (HF `ignore_merges` / tiktoken semantics), not verbatim.
            let mapped: Vec<char> = piece
                .bytes()
                .map(|b| self.byte_to_char[b as usize])
                .collect();
            if self.ignore_merges {
                let s: String = mapped.iter().collect();
                if let Some(&id) = self.vocab.get(&s) {
                    out.push(id);
                    continue;
                }
            }
            let mut syms: Vec<u32> = mapped
                .iter()
                .map(|c| {
                    self.vocab
                        .get(c.encode_utf8(&mut [0; 4]) as &str)
                        .copied()
                        .context("byte symbol missing from vocab")
                })
                .collect::<Result<_>>()?;
            loop {
                let best = syms
                    .windows(2)
                    .enumerate()
                    .filter_map(|(i, w)| self.merges.get(&(w[0], w[1])).map(|&(r, m)| (r, i, m)))
                    .min();
                let Some((_, i, m)) = best else { break };
                syms[i] = m;
                syms.remove(i + 1);
            }
            out.extend_from_slice(&syms);
        }
        Ok(())
    }

    /// Raw bytes for a token (special tokens render as their literal text).
    pub fn token_bytes(&self, id: u32) -> Vec<u8> {
        let Some(t) = self.tokens.get(id as usize) else {
            return Vec::new();
        };
        if self.is_special[id as usize] {
            return t.as_bytes().to_vec();
        }
        t.chars()
            .map(|c| self.char_to_byte.get(&c).copied().unwrap_or(b'?'))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HY4_MODEL: &str = "/mnt/models/hy4-flash-gguf/Hy4-flash-Q4_K_M-00001-of-00002.gguf";

    fn hy4_tokenizer() -> Option<Tokenizer> {
        let path = std::path::Path::new(HY4_MODEL);
        if !path.exists() {
            eprintln!("skipping: {} not present", path.display());
            return None;
        }
        let g = Gguf::open_allow_split(path).unwrap();
        assert_eq!(g.meta_str("tokenizer.ggml.pre").unwrap(), "hy_v4");
        Some(Tokenizer::from_gguf(&g).unwrap())
    }

    #[test]
    fn hy4_prompt_matches_llama_cpp_oracle() {
        let Some(tok) = hy4_tokenizer() else { return };
        // llama.cpp oracle (`tokenize_hy4`): 12433,11,1215,2046,341
        assert_eq!(
            tok.encode("Hello, my name is").unwrap(),
            [12433, 11, 1215, 2046, 341]
        );
    }

    #[test]
    fn hy4_pre_tokenizer_matches_llama_cpp_oracle() {
        let Some(tok) = hy4_tokenizer() else { return };
        // Token ids produced by the llama.cpp oracle for the same GGUF. In particular
        // digits are grouped 1-3 at a time (`\p{N}{1,3}`), unlike the qwen35 fallback.
        for (text, expected) in [
            ("1234", vec![6636, 19]),
            ("1234567", vec![6636, 17243, 22]),
            ("1234567890", vec![6636, 17243, 29041, 15]),
            ("abc123def", vec![22354, 6636, 2345]),
            (",my name", vec![11, 4621, 2046]),
            (
                "Hello, world! It's 2026.",
                vec![12433, 11, 3048, 0, 1177, 715, 220, 983, 21, 13],
            ),
            ("café", vec![66, 2592, 729]),
            (
                "naïve café — 東京 🚀",
                vec![3231, 99726, 75970, 2227, 220, 37248, 96542, 222],
            ),
            ("  indented\ttab", vec![220, 1189, 31471, 197, 20484]),
            ("foo_bar", vec![17726, 64006]),
            ("It's 2026.", vec![2294, 715, 220, 983, 21, 13]),
            (
                "一龥぀ゟ゠ヿ",
                vec![398, 3275, 98, 408, 222, 581, 253, 581, 254, 690, 123],
            ),
            ("Hello,world", vec![12433, 11, 25509]),
            ("  hello   world", vec![220, 33146, 256, 3048]),
        ] {
            let ids = tok.encode(text).unwrap();
            assert_eq!(ids, expected, "oracle mismatch for {text:?}");
            let bytes: Vec<u8> = ids.iter().flat_map(|&i| tok.token_bytes(i)).collect();
            assert_eq!(String::from_utf8(bytes).unwrap(), text);
        }
    }

    #[test]
    fn hf_json_roundtrip() {
        let byte_to_char = bytes_to_unicode();
        let mut vocab = serde_json::Map::new();
        for (b, c) in byte_to_char.iter().enumerate() {
            vocab.insert(c.to_string(), serde_json::json!(b));
        }
        vocab.insert("ab".into(), serde_json::json!(256));
        vocab.insert("<|eot|>".into(), serde_json::json!(257));
        let json = serde_json::json!({
            "model": {
                "type": "BPE",
                "vocab": vocab,
                "merges": [["a", "b"]],
                "ignore_merges": false,
            },
            "added_tokens": [{"id": 257, "content": "<|eot|>", "special": true}],
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": OLMO_PRE}, "behavior": "Removed", "invert": true},
            ]},
        })
        .to_string();
        let tok = Tokenizer::from_hf_json_str(&json, 257).unwrap();
        assert_eq!(tok.encode("ab").unwrap(), vec![256]);
        assert_eq!(tok.encode("a b").unwrap(), vec![97, 32, 98]);
        assert_eq!(*tok.encode("x<|eot|>").unwrap().last().unwrap(), 257);
        for text in ["Hello, world!", "naïve café 東京", "1234567 x=y+z;\r\n"] {
            let ids = tok.encode(text).unwrap();
            let bytes: Vec<u8> = ids.iter().flat_map(|&i| tok.token_bytes(i)).collect();
            assert_eq!(String::from_utf8(bytes).unwrap(), text);
        }
    }

    #[test]
    fn roundtrip() {
        let path = std::path::Path::new(crate::DEFAULT_MODEL);
        if !path.exists() {
            eprintln!("skipping: {} not present", path.display());
            return;
        }
        let g = Gguf::open(path).unwrap();
        let tok = Tokenizer::from_gguf(&g).unwrap();
        for text in [
            "Hello, world! It's 2026.",
            "<|im_start|>user\nnaïve café — 東京 🚀\n\n  indented\ttab<|im_end|>\n",
            "1234567 x=y+z;\r\n",
        ] {
            let ids = tok.encode(text).unwrap();
            let bytes: Vec<u8> = ids.iter().flat_map(|&i| tok.token_bytes(i)).collect();
            assert_eq!(String::from_utf8(bytes).unwrap(), text);
        }
        let ids = tok.encode("<|im_start|>user").unwrap();
        assert_eq!(ids[0], tok.token_id("<|im_start|>").unwrap());
        // Digits split one per token (\p{N} alternative).
        assert_eq!(tok.encode("123").unwrap().len(), 3);
    }

    fn write_json(name: &str, json: serde_json::Value) -> std::path::PathBuf {
        let path =
            std::env::temp_dir().join(format!("burn-vllm-{name}-{}.json", std::process::id()));
        std::fs::write(&path, serde_json::to_vec(&json).unwrap()).unwrap();
        path
    }

    fn hf_json(ignore_merges: bool, merges: serde_json::Value) -> serde_json::Value {
        serde_json::json!({
            "added_tokens": [
                {"id": 0, "content": "<unk>", "special": true},
                {"id": 1, "content": "<s>", "special": true},
                {"id": 2, "content": "</s>", "special": true}
            ],
            "normalizer": null,
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": "\\s*[^\\s]+"}, "behavior": "Isolated"},
                {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false}
            ]},
            "post_processor": {"type": "TemplateProcessing",
                "single": [
                    {"SpecialToken": {"id": "<s>", "type_id": 0}},
                    {"Sequence": {"id": "A", "type_id": 0}},
                    {"SpecialToken": {"id": "</s>", "type_id": 0}}
                ],
                "special_tokens": {
                    "<s>": {"id": "<s>", "ids": [1], "tokens": ["<s>"]},
                    "</s>": {"id": "</s>", "ids": [2], "tokens": ["</s>"]}
                }},
            "model": {
                "type": "BPE",
                "ignore_merges": ignore_merges,
                "vocab": {"<unk>": 0, "<s>": 1, "</s>": 2, "h": 3, "i": 4, "hi": 5, "Ġthere": 6},
                "merges": merges
            }
        })
    }

    #[test]
    fn hf_tokenizer_json() {
        // ignore_merges: a piece present verbatim in the vocab skips the merge loop.
        let path = write_json("tok-ignore", hf_json(true, serde_json::json!([["h", "i"]])));
        let tok = Tokenizer::from_hf_json(&path).unwrap();
        std::fs::remove_file(&path).ok();
        assert_eq!(tok.encode("hi there").unwrap(), vec![5, 6]);
        assert_eq!(tok.encode_sequence("hi").unwrap(), vec![1, 5, 2]);
        assert_eq!(tok.eos, 2);

        // Without ignore_merges the byte symbols are merged by rank.
        let path = write_json("tok-merge", hf_json(false, serde_json::json!([["h", "i"]])));
        let tok = Tokenizer::from_hf_json(&path).unwrap();
        std::fs::remove_file(&path).ok();
        assert_eq!(tok.encode("hi").unwrap(), vec![5]);

        let path = write_json("tok-nomerge", hf_json(false, serde_json::json!([])));
        let tok = Tokenizer::from_hf_json(&path).unwrap();
        std::fs::remove_file(&path).ok();
        assert_eq!(tok.encode("hi").unwrap(), vec![3, 4]);
    }

    /// `BURN_TEST_TOKENIZER_JSON=path/to/tokenizer.json` exercises the real Tekken file.
    #[test]
    fn real_tokenizer_json() {
        let Ok(path) = std::env::var("BURN_TEST_TOKENIZER_JSON") else {
            return;
        };
        let tok = Tokenizer::from_hf_json(std::path::Path::new(&path)).unwrap();
        // Reference ids from HF `tokenizers` on the published file.
        for (text, want) in [
            (
                "Hello, world! naïve café 東京 🚀",
                vec![
                    1, 22177, 1044, 4304, 1033, 98355, 35858, 48798, 119685, 1154, 1128, 2,
                ],
            ),
            ("hi there", vec![1, 8101, 2156, 2]),
            (
                "What is the capital of France?",
                vec![1, 7493, 1395, 1278, 8961, 1307, 5498, 1063, 2],
            ),
        ] {
            let ids = tok.encode_sequence(text).unwrap();
            assert_eq!(ids, want, "{text}");
            // Round-trip through the byte-level decoder.
            let bytes: Vec<u8> = ids[1..ids.len() - 1]
                .iter()
                .flat_map(|&i| tok.token_bytes(i))
                .collect();
            assert_eq!(String::from_utf8(bytes).unwrap(), text);
        }
    }
}
