# EXP-002 · 64 项文本风格特征

所有特征只读原始 `text`。分词使用 Unicode 字母及数字序列，保留词中的直或弯撇号。词汇计数忽略大小写，并将两种撇号归一。句子按句末标点后的空白或换行近似切分，段落按空行切分。换行统计将 CRLF、CR 视为一个换行，字符及标点计数仍使用原始字符串。

| 分类 | 特征名 | 含义 |
| --- | --- | --- |
| 长度 | `characters`, `words`, `sentences`, `paragraphs` | 字符、词、句、段计数 |
| 长度 | `mean_sentence_words`, `std_sentence_words`, `max_sentence_words` | 每句词数均值、总体标准差、最大值 |
| 长度 | `mean_word_characters`, `std_word_characters` | 词长均值和总体标准差 |
| 词汇 | `unique_words`, `type_token_ratio`, `hapax_token_ratio`, `mean_type_frequency` | 词型数、词型数除以总词数、只出现一次的词数除以总词数、总词数除以词型数 |
| 词汇 | `uppercase_initial_word_ratio`, `all_caps_word_ratio`, `digit_character_ratio` | 首字母大写词占比、全大写词占比、数字字符占比 |
| 排版 | `markdown_headings`, `unordered_list_items`, `ordered_list_items` | ATX 标题行、无序列表项、有序列表项数量 |
| 排版 | `fenced_code_blocks`, `inline_code_spans`, `bold_spans`, `italic_spans`, `blockquote_lines` | 围栏代码块、反引号行内代码、粗体和斜体跨度、引用行数量，使用正则近似 |
| 排版 | `line_breaks`, `blank_lines`, `mean_paragraph_words` | 换行数、空白行数、每段平均词数 |
| 表达 | `first_person_ratio`, `second_person_ratio`, `connector_ratio`, `contrast_ratio`, `transition_ratio` | 固定词和短语匹配次数除以词数，词表见源码 |
| 表达 | `question_sentence_ratio`, `exclamation_sentence_ratio` | 以问号、感叹号结尾的句子占比 |

以下 15 组标点各生成两个特征。将表中的前缀分别拼接 `_count` 和 `_per_100_words` 即得到全部 30 个名称。

| 前缀 | 统计字符 |
| --- | --- |
| `comma` | 逗号 |
| `period` | 句号 |
| `semicolon` | 分号 |
| `colon` | 冒号 |
| `exclamation` | 感叹号 |
| `question` | 问号 |
| `single_quote` | 直单引号 |
| `double_quote` | 直双引号 |
| `curly_quote` | 弯单引号及弯双引号 |
| `parenthesis` | 左右圆括号 |
| `square_bracket` | 左右方括号 |
| `brace` | 左右花括号 |
| `hyphen` | ASCII、Unicode 连字符和不换行连字符 |
| `dash` | 数字宽度破折号、短破折号、长破折号、横线 |
| `slash` | 正斜杠 |

分母下限为 1，空集合的长度统计取 0。风格特征转为 float32 并检查有限性。每折独立拟合 StandardScaler，再把标准化后的风格矩阵乘以权重并与 TF-IDF 稀疏拼接。Word 和 Character 块的权重均为 1。
