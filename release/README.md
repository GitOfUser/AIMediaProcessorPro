# Release 说明

本目录存放预编译的 EXE 文件，供 Windows 用户直接使用（无需安装 Python）。

## 版本说明

| 文件 | 版本 | 说明 |
|------|------|------|
| `AIMediaProcessorPro_v10.exe` | v10 | 修复视频 AI 命名；使用 64 位 Python 打包；包含 moviepy + transformers + torch |

## 注意事项

- EXE 文件较大（~230MB），因为已内置所有 Python 依赖
- EXE 建议通过 **GitHub Releases** 上传，而非直接提交到仓库（避免 Git 仓库过大）
- Git 仓库的 `.gitignore` 已排除 `release/*.exe`

## 上传 Release 方法（GitHub）

```bash
# 方法一：GitHub 网页
# 进入仓库 → Releases → Create a new release → 上传 EXE

# 方法二：gh CLI
gh release create v10 release/AIMediaProcessorPro_v10.exe \
  --title "v10 - 修复视频AI命名" \
  --notes "修复视频处理中 moviepy 缺失导致无法重命名的问题"
```
