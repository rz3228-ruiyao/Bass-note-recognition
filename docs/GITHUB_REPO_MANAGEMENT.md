# GitHub 仓库管理

## 当前原则

GitHub 只管理可复现项目本体：

- `src/`
- `scripts/`
- `tests/`
- 核心 `docs/`
- `README.md`
- `pyproject.toml`
- `requirements.txt`
- 少量已经进入 Git 的小型 manifest

GitHub 不管理本地 artifact：

- `data/`
- `models/`
- `results/`
- `reports/`
- `external/`
- `_artifact_archive/`
- `.conda/`
- `.codex_tmp/`
- 含 token 的 `docs/USER_REQUIREMENTS.md`

## 数据和模型

大数据、音频、人工标注工作区、模型和实验结果只通过本地 registry / manifest 管理，不直接提交 GitHub。

如确实需要把某个小型 manifest 加入 Git，需要显式 `git add -f <path>`，并在提交说明里写清楚用途。

## 分支策略

当前只有 `main`。默认不在同一个工作区里制造大量长期分支；算法分支优先体现在：

- 模型文件名
- 参数配置
- `results/` / `reports/` 的 registry
- 文档中的主线判断

需要提交代码时，推荐使用短期分支名：

```text
codex/<topic>
```

## 提交流程

1. 先跑 `git status --short`，确认没有数据、音频、模型、token 文件进入待提交。
2. 只 stage 代码、测试、核心文档和必要小 manifest。
3. 如改算法，提交前至少运行相关单元测试或小型 smoke test。
4. 提交信息用动词开头，说明实际变化，例如 `Document onset annotation workflow`。
5. push 前再次检查 `.gitignore` 是否挡住本地 artifact。

## 当前注意事项

- `docs/USER_REQUIREMENTS.md` 记录了 Server 酱 sendkey，已被 `.gitignore` 忽略，不要公开提交。
- `data/annotation_review` 是人工标注工作区，不能进 GitHub。
- `_artifact_archive` 是可回滚归档区，不能进 GitHub。
- `reports/` 是本地运行报告和 registry 输出，默认不进 GitHub；关键结论应提炼到核心 docs。
