# 医疗 RAG 系统 (Medical RAG System)

一个基于 RAG (Retrieval-Augmented Generation) 架构的医疗文档问答系统，采用模块化设计，支持数据持久化、增量索引、服务层架构等核心功能。

## 📋 项目简介

本项目是一个完整的 RAG 系统实现，专门针对医疗文档进行优化。系统使用向量数据库 Milvus 进行文档检索，结合大语言模型生成答案，实现了高效的医疗文档问答功能。

## ✨ 主要特性

- 🚀 **模块化架构**: 服务层设计，业务逻辑与 UI 分离
- 💾 **数据持久化**: SQLite 存储元数据，Milvus 存储向量数据
- 🔄 **增量索引**: 只索引新增文档，提升效率
- ⚙️ **配置管理**: TOML + Pydantic，支持环境变量覆盖
- 🔒 **安全性**: 输入验证、频率限制、资源限制
- 📊 **查询历史**: 自动记录查询历史和性能数据

## 🛠️ 技术栈

- **Web 框架**: Streamlit
- **向量数据库**: Milvus Standalone (Docker)
- **嵌入模型**: BAAI/bge-small-zh-v1.5
- **生成模型**: Qwen2.5-0.5B / Qwen2.5-1.5B / Qwen2.5-3B-Instruct
- **元数据存储**: SQLite
- **配置管理**: TOML + Pydantic
- **Python 版本**: 3.9+

## 📦 安装与配置

### 1. 克隆项目

```bash
git clone https://github.com/your-username/exp04-easy-rag-system.git
cd exp04-easy-rag-system
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 配置系统

复制示例配置文件并修改：

```bash
cp config.toml.example config.toml
```

编辑 `config.toml`，配置模型路径、Milvus 地址等参数。

### 4. 启动 Milvus (Docker)

```bash
docker-compose up -d
```

等待 Milvus 服务启动完成（约 30 秒）。

### 5. 准备数据

将医疗文档数据转换为 JSON 格式，保存在 `data/processed_data.json`。

参考 `convert_graphrag_multi.py` 进行数据转换。

## 🚀 运行

### 方式一：使用 Streamlit 直接运行

```bash
streamlit run app_improved.py
```

### 方式二：使用启动脚本

```bash
chmod +x run_improved.sh
./run_improved.sh
```

首次运行需要下载模型，可能需要 5-10 分钟。

## 📖 使用说明

1. **索引数据**: 在侧边栏点击"索引数据"按钮，系统会自动处理并索引文档
2. **查询问答**: 在输入框中输入问题，点击"获取答案"按钮
3. **查看历史**: 展开"查询历史"面板，查看之前的查询记录

## 📁 项目结构

```
exp04-easy-rag-system/
├── app_improved.py          # 主应用（推荐使用）
├── config_manager.py        # 配置管理模块
├── config.toml.example      # 配置文件示例
├── database.py              # SQLite 数据库管理
├── milvus_service.py        # Milvus 服务
├── services.py              # 服务层架构
│   ├── VectorStoreService   # 向量存储服务
│   ├── EmbeddingService     # 嵌入服务
│   ├── GenerationService    # 生成服务
│   ├── DocumentService      # 文档管理服务
│   └── RAGService           # RAG 核心服务
├── security.py              # 安全性模块
├── models_with_timeout.py   # 模型加载（带超时）
├── data_utils.py            # 数据工具
├── convert_graphrag_multi.py# 数据转换工具
├── docker-compose.yml       # Milvus Docker 配置
├── requirements.txt         # Python 依赖
└── README.md                # 本文件
```

## 🔧 配置说明

主要配置项（`config.toml`）：

- **模型配置**: 嵌入模型和生成模型的名称或路径
- **Milvus 配置**: 向量数据库连接参数
- **数据配置**: 数据文件路径、最大索引数
- **生成参数**: temperature、top_p、repetition_penalty 等
- **搜索配置**: top_k、相似度阈值
- **安全配置**: 频率限制、资源限制、超时时间

详细配置说明请参考 `项目架构说明.md`。

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

## 📄 许可证

本项目采用 MIT 许可证。详见 `LICENSE` 文件。

## 📚 相关文档

- [项目架构说明](./项目架构说明.md)
- [项目分析与改进建议](./项目分析与改进建议.md)

## ⚠️ 注意事项

1. **首次运行**: 需要下载模型，可能需要 5-10 分钟
2. **数据文件**: 需要准备 JSON 格式的数据文件
3. **数据库文件**: 首次运行会自动创建 SQLite 数据库
4. **模型缓存**: 模型会缓存到 `hf_cache/` 目录（已配置忽略，不会上传到 Git）

## 🐛 问题反馈

如果遇到问题，请提交 Issue 或联系维护者。
