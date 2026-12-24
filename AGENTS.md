# 项目长期偏好与开发规范（衣来 rely）

## 1. 用户科研背景与长期目标
- **身份与课题组**：同济大学工程智能研究院硕士研究生，研究方向为 AI 大模型，导师为汤凯华教授。
- **核心诉求**：
  1. 深度参与 AI 算法学习、模型训练与工程部署，全面提升就业竞争力（多模态算法与推理部署方向）。
  2. 以「衣来 rely」为载体产出高水平国际会议或期刊论文（目标档次：CVPR / ICCV / ECCV / ACM MM 或 IEEE TMM / TIP / PR）。
  3. 拥有导师提供的云端 GPU 训练条件；训练代码应默认兼容单卡 24GB 快速消融，并原生支持多卡 DDP / Accelerate 与更大参数模型扩展。
- **科研主线定位**：
  - 主攻 **因果去偏与可靠性校准的开放集商品 VLM**（契合汤凯华课题组因果去偏、基础模型置信度校准与长尾/开放世界泛化方向），并同步预测结构化材质/版型先验直接赋能实时 AR PBR 渲染。
- **协作与学习偏好**：
  - 采用 **架构师 + 导师式结对开发**：工程脚手架直接高质量实现；核心 AI 算法模块（Loss、校准器、训练循环、评测指标、量化导出）必须附带清晰数学公式与设计注释、留出消融开关，并向用户讲透原理，支持用户亲手在云端 GPU 上运行实验与调优。
- **导师沟通与论文立项现状**：
  - 导师（汤凯华教授）目前尚未得知用户在做「衣来 rely」项目；发表高水平论文必须经过导师的指导、把关与修改。
  - 沟通策略：不空手汇报也不闷头做完再汇报，应尽早将现有已跑通的实验数据、反直觉发现与核心科研问题（而非纯产品形态）整理成精简汇报材料（1-Page Proposal / 短 PPT），主动向导师立项汇报，争取课题定位确认、Story 拔高与后续算力/论文指导。

## 2. Git 版本控制与分支规范
- **可回溯提交**：每次完成一项工作或代码修改后，都必须使用清楚体现变更目的的提交信息创建 Git 提交，确保版本历史完整可追溯。
- **创新与大改动建分支**：
  - 日常小修小补、文档微调或局部缺陷修复可在当前分支直接提交；
  - **进行较大规模的功能开发、架构重构，或富有创新性的算法/实验性修改时，必须先创建独立的 Git 分支**（如 `feat/...`、`exp/...`、`research/...`），在该分支上迭代验证并保留清晰提交记录。
- **本机 Git 与云端同步环境约定**（避免重复排查）：
  - 本机未将 `git` 加入系统 `PATH`，须直接调用 WorkBuddy 内置 PortableGit（在沙箱外执行，即 `BypassSandbox: true`）：当前路径为 `D:\Users\Redmi\AppData\Local\Programs\WorkBuddy\versions\5.13.2\resources\vendor\PortableGit\cmd\git.exe`；若 WorkBuddy 升级导致版本号变化，用通配符 `D:\Users\Redmi\AppData\Local\Programs\WorkBuddy\versions\*\resources\vendor\PortableGit\cmd\git.exe` 定位。
  - 仓库位于 OneDrive 目录下，提交时应加 `-c gc.auto=0` 避免自动 `gc`/worktree 清理触发文件占用锁；远程仓库为 `origin`（`https://github.com/halchd5cv/rely-ar-vlm.git`）。
  - AutoDL 云端默认路径：仓库 `/root/autodl-tmp/rely-ar-vlm`、模型 `/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct`、数据 `/root/autodl-tmp/datasets`；云端拉取前如遇干跑产物冲突，先执行 `git checkout -- research/results/visual_memory_dryrun/` 再 `git pull --ff-only`。
