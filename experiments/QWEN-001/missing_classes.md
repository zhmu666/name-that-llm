# 18 类覆盖与缺口

| 官方标签 | Open Pool | OpenRouter/OpenAI | Proxy | 原始合计 | 去重后 |
|---|---:|---|---:|---:|---:|
| claude-fable-5 | 12773 | UNAVAILABLE | 0 | 12773 | 12773 |
| claude-opus-4-6 | 11168 | UNAVAILABLE | 0 | 11168 | 11168 |
| claude-opus-4-8 | 12158 | UNAVAILABLE | 0 | 12158 | 12158 |
| claude-opus-5 | 9880 | UNAVAILABLE | 0 | 9880 | 9880 |
| claude-sonnet-5 | 13248 | UNAVAILABLE | 0 | 13248 | 13248 |
| gemini-3.1-pro-preview | 10513 | UNAVAILABLE | 186 | 10699 | 10550 |
| gemini-3.6-flash | 18447 | UNAVAILABLE | 111 | 18558 | 18479 |
| gemini-3.7-flash | 3541 | UNAVAILABLE | 0 | 3541 | 3541 |
| gemini-3.8-flash | 23542 | UNAVAILABLE | 107 | 23649 | 23572 |
| glm-5.3 | 12450 | UNAVAILABLE | 0 | 12450 | 12450 |
| glm-5.3-flash | 12745 | UNAVAILABLE | 0 | 12745 | 12745 |
| gpt-5.5 | 14315 | UNAVAILABLE | 81 | 14396 | 14318 |
| gpt-5.6-luna | 18894 | UNAVAILABLE | 79 | 18973 | 18894 |
| gpt-5.6-sol | 14720 | UNAVAILABLE | 73 | 14793 | 14722 |
| gpt-5.6-terra | 15719 | UNAVAILABLE | 64 | 15783 | 15719 |
| gpt-6-astra | 11841 | UNAVAILABLE | 133 | 11974 | 11847 |
| kimi-k3 | 10516 | UNAVAILABLE | 0 | 10516 | 10516 |
| qwen3.8-max | 4566 | UNAVAILABLE | 0 | 4566 | 4566 |

OpenRouter/OpenAI 因 403 不可用，合计仅包含另外两份主数据。主表覆盖全部 18 类，未发现完全缺失类别。相对较少的是 gemini-3.7-flash（3,541）与 qwen3.8-max（4,566）。这些是候选条数，可靠可用数量还取决于来源和许可审核。

优先审核 Gemini 3.7 的实际路由证据，以及 Qwen3.8、Kimi、GLM 的代理与真实服务版本。当前没有数量层面的必需 API 缺口。若审核后仍有缺口，再考虑补充上述类别的可验证版本；本阶段不调用 API。
