# YieldKit 2 | 偶联反应回归和选条件
Python 3.12，在本目录运行。V1.md 说明原始表、来源、V1、限制与字段。仅加载可信权重。

    python -m pip install -r requirements.txt
    python v2.py predict SM SM_example.csv my_SM.csv
    python v2.py predict BH BH_example.csv my_BH.csv
    python recommend.py SM_data.csv SM_example.csv my_top10.csv

两个示例均取自训练集，仅作接口检查。Top10.csv 为示例推荐结果。SM 预测 UV 面积百分比，BH 预测原表 Output。均不能直接解释为分离产率。推荐脚本只按两列底物读取候选，忽略候选自带条件。历史表必须为同一反应系列、相同测量口径，列名和 SM_data.csv 一致。运行时先重算公开基准；自有数据只在本地处理。
对每个待查组合排除该组合记录，重复配方先取均值，逐条件分别按第一底物和第二底物计算历史均值 first 和 second。matched 为可用两侧的平均，一侧可用就取该侧，均缺失用 history。matched_roles=0 时没有个性化依据。support 为该条件的历史组合数。示例工具只列 support≥2 的前十名，不足时少列或为空。排名分数没有经过绝对产率校准。

## 评估复现
    python model.py train
    python v2.py train
    python compare.py
    python recommend.py

V2 复用 V1 的 oof 文件固定折，BH 另加按五个预期产物分组的留一验证。*_v2_metrics.csv 中无后缀为 V1，mean 为训练均值。*_v2_oof.csv 含折外预测。两角色按化学位点重排，提取分子量、LogP、TPSA、氢键供受体、可旋转键、位点 Gasteiger 电荷与邻域、离去原子等，拼接两组 Morgan 位指纹与预期产物减两底物的有符号位差、条件独热。ExtraTrees 80 棵树，种子 42。算法与特征同时更改，无法分离各自贡献。仅支持单一可识别芳基氯溴碘或三氟甲磺酸酯和芳基硼试剂或芳香伯胺，按规则生成预期产物，不处理竞争位点。核对输出 expected_product。公共 SM 仅一个预期产物，不能检验跨产物泛化。
ranking_v2.csv、matched_test.csv 按相同底物对折外比较。只保留该折有历史的条件，14 组各384个、1组192个。各组按预测取前十后统计实测均值，再等权平均。V1.md 对应旧评估。此处历史支持数在共同候选中均≥2。匹配法为探索性分析，未独立前瞻验证。

## 自有数据
    python v2.py local SM local.csv
    python v2.py predict local_SM candidates.csv predictions.csv

BH 同理。按反应及检测口径分表，输入 scaffold smiles、BB smiles、target_pct（0–100），至少一个分类列 Ligand、Base、Additive、Solvent、Catalyst、reagent1、reagent2。可加数值列 temperature_C、time_h、concentration_M、catalyst_eq。仅使用这些列名，补齐缺失并先聚合重复配方，候选表去掉标签。公开权重未学习连续条件，需自有历史数据重训。预测拒绝未见类别和超出训练范围的数值，额外列会被忽略。仅按可划分的分组评估，底物顺序需一致。其他反应类别需要新位点规则。
