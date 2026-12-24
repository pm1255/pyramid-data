window.PYRAMID_STAGES = [
    [
      ['Camera streams, tracked hands or joint records', '相机视频、手持位姿或关节记录'],
      ['Preserve source clocks and units. Anchor eligible UMI hands to the first valid right-hand pose. Keep video-only episodes free of action columns.',
       '保留原始时钟和单位。可对齐的 UMI 双手共用首个有效右手位姿作锚点。纯视频保留原有观测，不补造动作。'],
      ['Parquet, media and frame metadata', 'Parquet、视频与坐标信息'], 'conversion', 'pipeline.py'
    ], [
      ['Converted episodes', '转换后的片段'],
      ['Read the files back. Check timing and decoding, pose continuity and frame recovery, or joint units and actuator limits. Keep all nine flagged episodes for review.',
       '回读文件。分别核查时钟与解码、位姿连续性与坐标还原、关节单位与执行器范围。9 条异常记录保留原值并隔离。'],
      ['Pass and quarantine manifests', '通过清单与隔离清单'], 'quality', 'checks.py'
    ], [
      ['Eligible observations and evidence', '通过源质检的观测与证据'],
      ['Measure motion windows and independently review visual goals and Motion CoT. One additional episode had no releasable fields. Two raw model records passed an initial check, while canonical fields remain evidence-gated.',
       '提取运动窗，独立复核视觉子任务与 Motion CoT。另有 1 条片段没有可发布字段。仅 2 条原始模型记录通过初审，本体字段仍按证据逐项放行。'],
      ['Measurements, subtasks and motion records', '测量、子任务与动作清单'], 'annotation', 'annotation/driver.py'
    ], [
      ['All instructions + accepted measurements', '全部指令与核验通过的运动测量'],
      ['Match skills, objects, places and context in text. Summarize motion type, hand activity, direction and gripper events across valid windows. Preserve missing values.',
       '提取技能、物体、场景、环境线索。有效窗汇总出运动形式、双手活动、主轴方向和夹爪变化。缺失维度记为未知。'],
      ['Episode and window labels', '片段级与逐窗标签'], 'tags', 'analysis_tags.py'
    ], [
      ['Aligned bimanual UMI episodes', '已对齐且双手运动连续的 UMI 片段'],
      ['Group by source identity, then split 904 / 113 / 113 for training, validation and test. Fit scaling and cluster centres on training data only. Flag near neighbours for review.',
       '按来源标识分组，训练、验证、测试分别为 904、113、113 条。仅用训练集拟合标准化参数和簇中心，标记相似近邻。'],
      ['Split IDs, 12 clusters and neighbours', '分区、12 个轨迹簇及近邻'], 'trace', 'analysis_trajectory.py'
    ], [
      ['20,103 adjacent training pairs', '20,103 对相邻训练窗'],
      ['After 40 warm-up steps, compare each episode gradient with the validation gradient. Keep all 22 negative-cosine episodes. The test split has no role in scoring.',
       '预热 40 步后比较各片段梯度与验证梯度。余弦为负的 22 条片段仍保留。测试集不参与评分。'],
      ['Loss, gradient norm and cosine', '损失、梯度范数和方向余弦'], 'gradient', 'analysis_proxy.py'
    ], [
      ['Primary skills, clusters and gradient scores', '主技能、轨迹簇与梯度分数'],
      ['Compare uniform, coverage, gradient and combined samplers on next-window displacement. Each pair has at most three times the uniform probability.',
       '在下一窗位移预测任务上对比均匀、覆盖、梯度与联合采样。每个窗对的概率最多为均匀基线的 3 倍。'],
      ['Training probabilities and sampled pairs', '训练权重与抽样窗对'], 'results', 'analysis_proxy.py'
    ], [
      ['Validation curves and baseline', '验证曲线和均匀基线'],
      ['Compare the validation winner with uniform on held-out data. No test gain appeared. The next audit should address 38 cross-split neighbour pairs and limited device coverage.',
       '在留出集比较验证优选配方和均匀基线。本轮测试未见提升。后续优先核查 38 对跨分区近邻，并补充独立设备的数据。'],
      ['Test report and collection priorities', '测试报告与补采线索'], 'feedback', 'analysis.py'
    ]
  ];
window.PYRAMID_CASES = [
    ['HiFi A · Both hands use the right-hand pose at F0. The largest position error after recovery was 0.037 µm.',
     'HiFi A 的 453 帧共用第 0 帧的右手坐标系。还原后位置最大误差为 0.037 微米。'],
    ['ALOHA · Gripper values exceeded the declared limits in 178 of 400 frames. We held the episode for review.',
     'ALOHA 的 400 帧中有 178 帧夹爪值越界，整条记录待复核。'],
    ['HiFi A · The container leaves the microwave at F184–275. Only F184–200 has verified Motion CoT.',
     'HiFi A 的取物子任务覆盖第 184–275 帧。其中只有第 184–200 帧的 Motion CoT 通过核验。'],
    ['HiFi A · The most frequent direction is +X. Within F184–200, the right hand leads along −Z.',
     'HiFi A 整段最常见的方向为 +X，但第 184–200 帧由右手主导，主轴方向为 −Z。'],
    ['The 74 training episodes for “take out” span four clusters. Eleven fall into C08, including A and B.',
     '74 条“取出”训练片段分布在四个簇中，A、B 都属于包含 11 条“取出”记录的 C08。'],
    ['A and B share the same skill. Their gradient cosines with validation differ, at 0.340 and 0.561.',
     '同样是从微波炉取出餐盒，A、B 与验证集梯度的余弦分别为 0.340 和 0.561。'],
    ['Under the combined recipe, each pair from A receives 0.869× the uniform probability. B receives 1.145×.',
     '联合配方下，A、B 的单窗对概率分别为均匀基线的 0.869 倍和 1.145 倍。'],
    ['The combined recipe led on validation. Test error rose from 35.4241 to 35.4429 cm².',
     '联合配方在验证集上领先，留出测试误差却从 35.4241 升至 35.4429 cm²。']
  ];
