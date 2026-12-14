# 本机训练标签

此目录的真实 CSV 和 JSON 随私有服务器上传包提供，并在 Git 中忽略。

- labels_clean.csv：首图三分类结果，按原始患者 ID 去重。
- labels_review.csv：待核查的来源行与原因，不参与当前训练。
- duplicate_ids.csv：重复 ID 的合并或待核查记录。
- label_summary.json：类别数、输入工作簿 SHA256 与处理规则。

首图分类编码：0=正常，1=骨量减少，2=骨质疏松。
原始表的类别直接作为目标；BMD、T、Z、年龄、性别不作为本版本模型输入，也不用于重算分类标签。
