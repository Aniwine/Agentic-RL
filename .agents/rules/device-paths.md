---
trigger: always_on
description: 多设备路径映射。会话会在多台电脑之间迁移，历史消息/产物里可能出现“另一台设备”的路径。
---
# 多设备路径映射（自动生成，勿手改；改 agy-sync/agy_sync.json 后运行 `python agy_sync.py rules`）

本会话/项目会在下列设备之间同步。**先根据环境信息里的 OS（或运行 `uname` / `echo %OS%`）判断自己当前在哪台设备**，
之后所有读写文件、运行命令都必须使用**当前设备**的路径。

### 设备 `home` — OS: **linux**

| 逻辑名 | 路径 |
|---|---|
| `HOME` | `/home/luocheng` |
| `AGY_HOME` | `/home/luocheng/.gemini/antigravity` |
| `WS:rl` | `/media/luocheng/luocheng1/Agentic RL` |

### 设备 `home-win` — OS: **windows**

| 逻辑名 | 路径 |
|---|---|
| `HOME` | `C:\Users\25832` |
| `AGY_HOME` | `C:\Users\25832\.gemini\antigravity` |
| `WS:rl` | `E:\Agentic RL` |

### 设备 `work` — OS: **windows**

| 逻辑名 | 路径 |
|---|---|
| `HOME` | `C:\Users\Administrator` |
| `AGY_HOME` | `C:\Users\Administrator\.gemini\antigravity` |
| `WS:rl` | `D:\project\Agentic-RL` |

### 设备 `personal_pc` — OS: **windows**

| 逻辑名 | 路径 |
|---|---|
| `HOME` | `C:\Users\luocheng` |
| `AGY_HOME` | `C:\Users\luocheng\.gemini\antigravity` |
| `WS:rl` | `F:\Agentic RL` |

## 规则
1. 历史对话、产物(artifacts)、笔记中若出现**其它设备**的路径，只把它当作同一位置的另一种写法，按上表换算成当前设备路径再访问；不要因为“路径不存在”就判定文件丢失。
2. 新写入文件/文档时，项目内文件优先用**相对工作区根目录的相对路径**，避免再引入绝对路径。
3. 不要把某一台设备的绝对路径硬编码进代码、配置或脚本；确需路径时读环境变量或配置。
4. 命令行方言随 OS 变化：Linux/macOS 用 bash，Windows 用 PowerShell（路径分隔符 `\`，含空格的路径要加引号）。
5. Antigravity 数据目录（会话 `.pb` 与 brain 产物）见上表 `AGY_HOME`，不要手动编辑 `.pb`；同步请用 `agy_sync.py`。
