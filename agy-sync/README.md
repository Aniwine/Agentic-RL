# agy-sync：在公司电脑 / 自己电脑之间迁移同一个 Antigravity 会话

## 1. 会话记录在哪里

两个系统的目录结构相同，只是根目录不同（`~` = 用户主目录）：

| 内容                                    | Linux / macOS                                                                           | Windows                                                                                 |
| --------------------------------------- | --------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------- |
| Antigravity 数据根（下称 `AGY_HOME`） | `~/.gemini/antigravity/`                                                              | `C:\Users\<用户名>\.gemini\antigravity\`                                              |
| 会话本体（旧版 .pb / 新版 SQLite .db+.db-wal） | `AGY_HOME/conversations/<会话ID>.db`                                                  | `AGY_HOME\conversations\<会话ID>.db`                                                  |
| 产物/计划/transcript（可读 md/jsonl）   | `AGY_HOME/brain/<会话ID>/`                                                            | `AGY_HOME\brain\<会话ID>\`                                                            |
| 编辑器侧 UI 状态（侧边栏索引）          | `~/.config/Antigravity/User/globalStorage/` 或 `~/.config/Code/User/globalStorage/` | `%APPDATA%\Antigravity\User\globalStorage\` 或 `%APPDATA%\Code\User\globalStorage\` |

> 以上依据 Antigravity 公开资料与本机目录结构。个别版本（如独立 IDE）可能是 `~/.gemini/antigravity-ide/`。
> 我在当前沙箱里看不到你真实的 `conversations/` 内容，所以请在两台机器上都跑一次 `python agy_sync.py doctor` 确认；
> `init` 会自动挑“最近有 .pb 的目录”，不对就用 `--agy-home` 指定。

## 2. 用法

需要 Python ≥ 3.8，无第三方依赖。整个 `Agentic RL` 目录是一个 git 仓库（https://github.com/Aniwine/Agentic-RL），`agy-sync/` 在里面，通过 GitHub 在两台电脑之间传递。

**另一台电脑第一次拉取**（`agentic-rl-lab` 是上游 datawhalechina/agentic-rl-lab 的 submodule）：

```bash
git clone --recursive https://github.com/Aniwine/Agentic-RL.git "Agentic RL"
# 已 clone 但没带 --recursive: git submodule update --init
```

**每台电脑只做一次**（别名 `rl` 指向“硬盘上的项目根目录”，两边别名相同、路径各自填本机的挂载位置）：

```bash
# Windows（盘符以实际为准）
python agy_sync.py init --name work --ws "rl=E:\Agentic RL"
# Linux
python3 agy_sync.py init --name home --ws "rl=/media/luocheng/luocheng1/Agentic RL"
python3 agy_sync.py rules          # 生成 .agents/rules/device-paths.md，告诉 Antigravity 两边的路径
python3 agy_sync.py list           # 找到要同步的那个会话
python3 agy_sync.py pin <会话ID前缀> # 加入同步清单（写进 agy_sync.json，两台电脑共享；想加新会话就再 pin 一次）
python3 agy_sync.py doctor
```

**日常切换（只动同步清单里的会话；也可 `export <ID前缀>` 只动其中一个）：**

```bash
# 离开这台电脑前（先退出 Antigravity）
python agy_sync.py export
git add -A; git commit -m "sync from <设备名>"; git push

# 到另一台电脑后（先退出 Antigravity）
git pull
python agy_sync.py status    # 看最新导出来自哪台设备、本机该 import 还是 export
python agy_sync.py import
```

`status` 示例输出：

```
📌 32321e2b-...  如何在不同电脑上迁移同一个 antigravity 会话
     最新导出: home  2026-12-21 22:51:00
     本机状态: 同步目录更新 -> 需 import
     导出历史: home@12-21 22:51  ←  work@12-21 09:10  ←  home@12-20 23:02
```

每次 export 会把设备名/时间追加到 `manifest.json` 的 `history`（保留最近 20 条）。如果 import 时发现最新导出就来自本机，会提示“另一台的进度可能还没 export/push”。

接力是对称的：公司 export → 家里 import → 家里 export → 公司 import → …

**增删会话：** 新会话在“创建它的那台电脑”上 `pin <ID>` 再 `export`；另一台电脑直接 `import`（清单在共享配置里）。`unpin <ID>` 只是不再同步，不会删除任何会话数据。

## 3. 它如何“自适应路径”

1. **导出时**：`brain/` 里所有文本文件，把本机的 `HOME`/`AGY_HOME`/各工作区路径（原样、`/` 形式、JSON 转义 `\\` 形式、`file:///` URI、VS Code 的 `d%3A` 形式）替换成设备无关的 `{{AGY:WS:rl|native}}` 之类的 token。
2. **导入时**：按本机配置还原成本机路径，并修正路径后续的分隔符（`\` ↔ `/`），`.json/.jsonl` 里自动做反斜杠转义，保证 JSON 不损坏。
3. **规则文件**：`device-paths.md`（`trigger: always_on`）让 Antigravity 知道“同一个位置在不同设备上的路径”，遇到历史里另一台设备的路径时自己换算，并尽量用相对路径。
4. `.pb` 是不透明二进制，**原样复制，不改写**。

## 4. 安全机制

- **冲突检测**：本机记录每个会话上次同步的指纹。若你在公司继续了会话但忘了导出，回家又在另一边改了，`export`/`import` 会拒绝覆盖，提示 `--force`。
- **自动备份**：`import` 覆盖前把本机旧版备份到 `AGY_HOME/.agy_sync_backup/<时间>/`。
- Antigravity 在运行时 `import` 会被拒绝（`--ignore-running` 可跳过）。

## 5. 已知限制（请知悉）

- `.pb` 内部若嵌了绝对路径无法改写（项目在移动硬盘上、相对结构一致，所以影响很小），`rules` 生成的规则会让模型自己换算。
- 侧边栏的会话列表索引可能存放在编辑器的 `state.vscdb` 中。导入后若列表里没出现会话，先“打开文件夹”重新打开该工作区；仍不行再反馈，我们可以再加索引同步（目前不碰 vscdb，避免损坏编辑器状态）。
- 同一会话请“接力”而不是两边同时用。
