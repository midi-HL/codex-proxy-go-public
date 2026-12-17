# codex-proxy-go

Go 标准库实现的多站模型代理。支持 Responses、Chat Completions、Messages 和 Responses Compact。v4.8 加入同模型切站、热加载、并发限制和可暂停的旧版通道。

## 快速开始

使用 Go 1.23 或更高版本，在项目目录运行以下命令。

```bash
umask 077
mkdir -p config
cp -n config.example.yaml config.yaml
go build -trimpath -o codex-proxy-go .
```

1. 查看 `config.yaml` 中的上游地址，保留自己有权使用的站点和模型。示例为五站配置，模型名和可用性取决于各站实际服务。
2. 按 `key_json_file` 指定的位置保存本站专用密钥。相对路径以可执行文件目录为基准。使用权限为 600 的文件，不在命令行传密钥。
3. 运行 `./codex-proxy-go --config config.yaml`。示例仅监听 `127.0.0.1:8080`。开放网络访问前先配置入站鉴权和 TLS。
4. 用 `curl http://127.0.0.1:8080/health` 查看进程状态。用 `GET /v1/models` 查看已配置且有启用密钥的模型。列表不代表上游当前可用，也不主动向上游探活。

密钥 JSON 支持 `key` 或 `keys`。下面的占位符需替换为本站的密钥。

```json
{"keys":[{"key":"REPLACE_ME","enabled":true,"max_concurrent":5},{"key":"SECOND_KEY","enabled":false}]}
```

### 轮换与热加载

- 同一模型 ID 的站点共享候选池，数字较小的 `priority` 优先。示例的 `balance_by_site: true` 在同级站点间平均轮换，再各自轮换密钥。关闭时按密钥轮换。
- 示例把 12zx、openminds 和 keyruo 设为主站，chatflowsai 作为第二级，omniai 为最后一级。单钥默认 5、单站默认 10、顶层 `max_concurrent_total` 默认 10。0 表示取消相应上限。生成和压缩共用配额，流式请求到响应体关闭才释放。满载优先切到有余量的候选，全部满载则等待，超时或取消会退出。
- 模型、站点、密钥可用 `enabled: false` 暂停。模型 `name` 和 `group` 只用于展示。模型级 `upstream_model` 设置别名，站点级同名字段优先且作用于本站所有模型。xhigh 别名会设置推理档位，保留客户端模型 ID。上游实际模型由服务提供方决定。
- `fallback_enabled: false` 暂停旧版 GPT 和 Claude 通道，保留配置文件。未指定模型时用 `forced_model`。未知或已停用的模型返回 503。新站默认 `turn_limit: false`，不做轮数合并、密文清理和窗口注入。生成请求仍进行必要的协议转换并移除旧会话标识。
- 配置与密钥文件每秒检查一次。提供方、模型、入站密钥分组、并发和冷却配置可热更新。建议通过同目录临时文件和原子重命名更新。在途请求可以完成，仍在排队的旧配置请求返回 503，可由客户端重试。错误格式沿用上一份配置。缺失密钥文件会让对应站点退出候选，补齐后自动恢复。清空所有入站鉴权、监听地址、旧通道密钥路径等启动设置需重启。恢复旧通道需要显式设为 `true`。
- 网络故障、401、402、408、429、500、502、503、504、明确的配额或模型不可用错误可触发切换。明确拒绝当前客户端或模型的 403 跳过该站，其他 403 与普通 400 默认直接返回。站点可用 `retry_statuses: "401,402,429,502,503,504"` 覆盖 HTTP 重试列表。每个候选最多失败一次。已开始正文或工具输出后不重放，客户端断开也不重试。
- 生成请求遇到限流或服务故障会触发站点冷却，默认 30 秒。`site_cooldown_seconds` 与 `key_cooldown_seconds` 设为 0 可关闭相应冷却。Compact 的 429 只冷却单钥。示例用 `header_timeout_seconds: 35` 限制等待响应头的时间，收到头后继续正常读取长流。全部候选冷却时新请求返回 503。

## 入站 API 密钥分组

在 `config.yaml` 顶层添加 `api_key_groups` 即可启用入站鉴权。下面都是示例占位符，
使用时换成自己的入站密钥，限制配置文件的读取权限，不要把实际密钥提交到仓库。

```yaml
api_key_groups:
  - name: passthrough
    header_replacement: false
    keys:
      - "sk-example-passthrough"
      - "another-example"
  - name: normalized
    header_replacement: true
    keys:
      - "sk-example-normalized"
```

可配置多组，每组至少一把密钥。组名唯一，密钥在所有组内及组间都不能重复。
密钥为任意非空字符串，无前缀或长度要求；首尾空白会去除，含特殊字符时建议加引号。
请用空格缩进并按示例写 `keys` 子列表。空组、空密钥、重复字段或未知字段会导致配置加载失败。

启用分组后，`GET /v1/models`、`POST /v1/chat/completions`、`POST /v1/responses`、
`POST /v1/responses/compact` 和 `POST /v1/messages` 都必须携带
`Authorization: Bearer <key>` 或 `x-api-key: <key>`，
二选一且只发一次。缺失、错误或重复凭据统一返回 HTTP 401 和 OpenAI 风格的
`error` 对象，不披露分组。`GET /health` 始终免鉴权。代理对密钥摘要做恒定时间比较，
启动日志只列分组和密钥数量。入站密钥不转发给上游；上游仍使用各通道原有的密钥池。

**按请求选择头策略**：分组名和顺序不决定行为，组内 `header_replacement` 覆盖全局开关。

- `false`（默认，示例第一组）：透传真实客户端提供的 `User-Agent`、`originator`、
  `version`、`OpenAI-Beta`、`x-app`、`anthropic-version`、`anthropic-beta`，
  排除 `Connection` 指定的逐跳头。
- `true`（示例第二组）：仅规范化请求头。移除客户端身份和测试特性头，使用中性
  `User-Agent: codex-proxy-go/4.6`，保留客户端提供的 `anthropic-version`；
  Claude 通道或 `/v1/messages` 未提供该头时使用 `2023-06-01`。

分组模式不使用 `fingerprint_headers` 或 `claude_headers`，也不在请求体中补写官方客户端身份。
规范化不冒充官方客户端，不能保证上游接受不支持的客户端。

主通道、Claude 和 provider 使用相同的分组策略。分组时，provider 的 `headers` 不能覆盖
上述受管头，其他附加头照常生效。`turn_limit: false` 的 provider 也会先应用分组头策略，
但仍不加窗口头、不启用轮数限制。分组不改变模型路由、上游密钥轮换或历史合并规则。

**未配置分组时**：省略整个 `api_key_groups` 字段即保留 v4.5 行为，**不做入站鉴权**。
全局 `header_replacement` 默认 `false`（透传）；`true` 的旧指纹头替换仅为兼容保留，
已弃用，不推荐启用。provider 的 `headers` 仍优先，`turn_limit: false` 时沿用旧的早退逻辑，
不使用全局身份头策略。

## 根目录版本

代理使用 Go 标准库，提供 `GET /health`、`GET /v1/models` 以及三个生成入口
`POST /v1/responses`、`POST /v1/chat/completions` 和 `POST /v1/messages`，
另有专用压缩接口 `POST /v1/responses/compact`。
模型优先匹配独立 provider。允许旧通道时再匹配 Claude 和主通道。

启用轮数策略时，默认每 80 次请求轮换窗口。历史超过 90 个 assistant 连续段或 600 项时提前合并，
早期记录按每块最多 20 段转成文本，通常保留最近 30 段的结构和工具调用配对。
这些阈值保持不变。合并会增加格式标记，保留长串也可能增加请求大小。

### 工具结果和加密内容

| 配置项 | 默认值 | 生效范围 |
| --- | --- | --- |
| `strip_encrypted_outputs` | `true` | 三个生成入口在主通道及启用 `turn_limit` 的 provider 发送前清理工具结果。合并时也处理早期文本和近期结构化记录中的显式加密内容。 |
| `encrypted_content_retry` | `true` | 仅在上述通道的 `/v1/responses` 收到明确解密错误且尚未开始输出时，尝试移除显式加密内容后重试一次。找不到可改项就返回错误。 |

两个开关独立。只移除条目或内容块的 `encrypted_content` 字段，并将明确标记为
`type: encrypted` 或 `type: encrypted_content` 的块替换为说明。同项明文、
空结果、调用参数和 `call_id` 保留。不会根据长度或字符集改写哈希、UUID、路径、
编码串或 JSON 业务数据。无标记密文也会保留，上游仍可能拒绝它。
首发清理仅检查工具结果，合并和解密重试还检查 reasoning、agent_message 等历史项。
Claude 参与历史合并但不清理，关闭 `turn_limit` 的 provider 跳过这两项处理。

图片、文件等附件在结构化记录中保留。合并成纯文本时，用说明标出无法传送的
附件类型和原因。代理无法恢复客户端已经丢弃的明文，也不会自动重跑工具。

### 上游终态与错误

三个生成入口只在确认成功终态后返回成功聚合结果或发送结束标记。Responses
上游需要有效的 `response.completed`。Chat 上游需给出成功的 `finish_reason`，
`length`、`content_filter` 等未完成状态会传达给客户端。只收到 `[DONE]`、
中途断开、缺失完成事件、SSE 解析失败、`error`、`response.failed` 或
`response.incomplete` 都按失败处理。收到正文或工具输出后不再重放请求。

- 发头前保留上游 HTTP 错误状态，生成请求的错误正文最多读取 1 MiB。启用分组且正文是
  有效 JSON 时原样返回，其他情况将错误正文放在 `error.message` 中。
  聚合遇到 SSE 失败时优先采用事件中的 HTTP 错误码，缺省返回 502，超时返回 504。
- 流式响应发头后无法改写 HTTP 状态，最后一条为 `event: error`，载荷包含
  `status` 和 `error`。不再发送成功的 `finish_reason`、`stop_reason`、
  `response.completed`、`message_stop` 或 `[DONE]`。客户端应将已有片段视为未完成。

### 专用压缩接口

`POST /v1/responses/compact` 与生成入口共用入站鉴权和分组请求头策略，
按模型路由和密钥池转发到上游同一路径。
即使 provider 的生成接口配置为 Chat，压缩仍使用 Responses 的 JSON 接口。
代理应用模型映射，保留压缩输入和客户端传入的参数，不强制流式、不提前合并，
也不在本地生成摘要。返回上游的状态和正文，包括不支持该端点时的 404 或 405。
上游能否压缩以及客户端是否使用此接口，需分别确认。

### 本地验证

在根目录运行 `go vet .`、`go test .` 和 `go test -race .`。
测试使用合成数据和本地模拟上游，无需生产凭据。

## 许可

[MIT](LICENSE)
