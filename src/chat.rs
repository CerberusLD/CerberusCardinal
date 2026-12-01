//! Plantillas de chat. En lugar de un interprete Jinja completo, se detecta la
//! familia de plantilla a partir de `tokenizer.chat_template` del GGUF.

#[derive(Clone, Debug)]
pub struct Message {
    pub role: String,
    pub content: String,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Template {
    ChatMl,
    /// variante de ChatML con etiquetas <|ifm|im_start|> / <|ifm|im_end|> y <ifm|think>
    Ifm,
    Llama3,
    Gemma,
    Llama2,
    #[allow(dead_code)]
    Plain,
}

impl Template {
    pub fn detect(tpl: Option<&str>, arch: &str) -> Template {
        if let Some(t) = tpl {
            if t.contains("<|ifm|im_start|>") {
                return Template::Ifm;
            }
            if t.contains("<|im_start|>") {
                return Template::ChatMl;
            }
            if t.contains("<|start_header_id|>") {
                return Template::Llama3;
            }
            if t.contains("<start_of_turn>") {
                return Template::Gemma;
            }
            if t.contains("[INST]") {
                return Template::Llama2;
            }
        }
        match arch {
            "qwen2" | "qwen3" => Template::ChatMl,
            a if a.starts_with("gemma") => Template::Gemma,
            _ => Template::ChatMl,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Template::ChatMl => "chatml",
            Template::Ifm => "ifm",
            Template::Llama3 => "llama3",
            Template::Gemma => "gemma",
            Template::Llama2 => "llama2",
            Template::Plain => "plain",
        }
    }

    /// Renderiza la conversacion y deja el prompt listo para la respuesta del asistente.
    /// `think`: Some(false) desactiva el razonamiento en modelos tipo Qwen3.
    pub fn render(self, msgs: &[Message], think: Option<bool>, bos: &str) -> String {
        let mut s = String::new();
        match self {
            Template::ChatMl => {
                // ultima consulta real del usuario (las respuestas de herramientas no cuentan)
                let last_user = msgs.iter().rposition(|m| m.role == "user" && !m.content.trim_start().starts_with("<tool_response>"));
                for (i, m) in msgs.iter().enumerate() {
                    let mut content = m.content.clone();
                    // Qwen3: quitar el razonamiento de turnos anteriores
                    if m.role == "assistant" && last_user.is_some_and(|lu| i < lu) {
                        if let Some(p) = content.find("</think>") {
                            content = content[p + 8..].trim_start().to_string();
                        }
                    }
                    s += &format!("<|im_start|>{}\n{}<|im_end|>\n", m.role, content);
                }
                s += "<|im_start|>assistant\n";
                match think {
                    Some(false) => s += "<think>\n\n</think>\n\n",
                    Some(true) => s += "<think>\n",
                    None => {}
                }
            }
            Template::Ifm => {
                for m in msgs {
                    if m.role == "assistant" {
                        let c = match m.content.find("</ifm|think>") {
                            Some(p) => m.content[p + 12..].trim_start(),
                            None => m.content.as_str(),
                        };
                        s += &format!("<|ifm|im_start|>assistant\n<ifm|think>\n</ifm|think>\n{c}<|ifm|im_end|>");
                    } else {
                        s += &format!("<|ifm|im_start|>{}\n{}<|ifm|im_end|>", m.role, m.content);
                    }
                }
                s += "<|ifm|im_start|>assistant\n<ifm|think>\n";
                if think == Some(false) {
                    s += "</ifm|think>\n";
                }
            }
            Template::Llama3 => {
                s += bos;
                for m in msgs {
                    s += &format!("<|start_header_id|>{}<|end_header_id|>\n\n{}<|eot_id|>", m.role, m.content.trim());
                }
                s += "<|start_header_id|>assistant<|end_header_id|>\n\n";
            }
            Template::Gemma => {
                s += bos;
                let mut sys = String::new();
                for m in msgs {
                    match m.role.as_str() {
                        "system" => {
                            sys = m.content.trim().to_string();
                        }
                        "assistant" | "model" => {
                            s += &format!("<start_of_turn>model\n{}<end_of_turn>\n", m.content.trim());
                        }
                        _ => {
                            let c = if sys.is_empty() {
                                m.content.trim().to_string()
                            } else {
                                format!("{}\n\n{}", std::mem::take(&mut sys), m.content.trim())
                            };
                            s += &format!("<start_of_turn>user\n{c}<end_of_turn>\n");
                        }
                    }
                }
                s += "<start_of_turn>model\n";
            }
            Template::Llama2 => {
                let mut sys = String::new();
                for m in msgs {
                    match m.role.as_str() {
                        "system" => sys = m.content.clone(),
                        "user" => {
                            s += bos;
                            if sys.is_empty() {
                                s += &format!("[INST] {} [/INST]", m.content.trim());
                            } else {
                                s += &format!("[INST] <<SYS>>\n{}\n<</SYS>>\n\n{} [/INST]", std::mem::take(&mut sys), m.content.trim());
                            }
                        }
                        _ => s += &format!(" {} </s>", m.content.trim()),
                    }
                }
            }
            Template::Plain => {
                for m in msgs {
                    s += &m.content;
                    s += "\n";
                }
            }
        }
        s
    }
}
