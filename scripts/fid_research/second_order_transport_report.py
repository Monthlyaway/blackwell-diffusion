"""Tabulate the frozen estimates and independent historical FID targets."""
from second_order_transport_study import OUT, METHODS, read, digest, require, atomic_write_text

LABELS={'sana':'SANA','flux':'FLUX.1-schnell'}


def write():
    sealed=read(OUT/'both_historical_choices.json')
    result=read(OUT/'results.json')
    require(result['choices']==digest(OUT/'both_historical_choices.json'),'Historical choices or results changed')
    lines=['# 用 128 个配对提示估计量化改动的图像 FID 差','',
        '对 FLUX.1-schnell，按一阶 FID 代理选配置，两折平均的留出 FID 遗憾从直接 FID128 的 0.16114 降至 0.07960，'
        '加入二阶修正后为 0.08228。SANA 的对应三项是 0.15089、0.15666、0.16386。'
        '四折中仅 SANA 第二折的二阶平均遗憾优于一阶。','',
        '每折仅使用 1,499 对 SVD32 生成图和匹配 MJHQ 参考图拟合锚点。三种选参规则共享 128 条查询的真实生成图，同提示、同种子比较三项原生物理配置。'
        '两种代理使用相同锚点。原始 FID128 需要查询行的参考图，计算一阶及二阶分数只需候选和 SVD32 的查询特征。'
        '每折有 64 次相互重叠的抽样。两个模型的全部选择先封存，再对相反折的 2,499 条提示重算标准 2048 维图像 FID。'
        '原有历史目标先前已公开，本轮复用已生成的图片。','',
        '## 配置选择与留出 FID','',
        '遗憾是所选配置的真实留出 FID 减去同折三个配置中最低的 FID。每格为平均遗憾和 64 次查询中选中最低 FID 的次数。','',
        '| 模型与折 | 留出 FID（SVD32 / I3 / 第三项） | FID128 | 一阶 | 二阶 | 二阶相对一阶改变选择后更好 / 更差 |',
        '|---|---|---:|---:|---:|---:|']
    parts=[]
    for model,folds in result['models'].items():
        path=OUT/(model+'_choices.json')
        require(digest(path)==sealed['choices'][model],'Changed model choices')
        lock=read(path)
        for f,row in enumerate(folds):
            names=lock['eligible']; target=row['target']; decisions=lock['folds'][f]
            vals=' / '.join(f'{target[k]:.4f}' for k in names)
            change=[target[d['choices']['second']]-target[d['choices']['first']] for d in decisions['draws']]
            entries=[f"{row['summary'][m]['mean_regret']:.5f} · {round(64*row['summary'][m]['best_fraction'])}" for m in METHODS]
            lines.append(f"| {LABELS[model]} {f} | {vals} | "+' | '.join(entries)+f" | {sum(v<0 for v in change)} / {sum(v>0 for v in change)} |")
            parts.append((model,f,row,names))
    lines+=['','I3 表示原生 output-MSE 优化权重。第三项在 SANA 为 smoothed NVFP4 rank 0，在 schnell 为公开 Nunchaku 模型。'
            'SANA 第 0 折最优为 I3，另三折最优均为 SVD32。结果保留源协议的同分优先顺序。','',
            '## 代理误差与符号','',
            '下表给出候选减 SVD32 的真实 FID2499 差，以及三种估计对该差值的平均绝对误差和与留出差值同号的比例。'
            '完整 JSON 同时保留每种物理部署的选择次数、均值、偏差和 RMSE。','',
            '| 模型与折 | 候选 | 真实 ΔFID | FID128 MAE · 同号 | 一阶 MAE · 同号 | 二阶 MAE · 同号 |',
            '|---|---|---:|---:|---:|---:|']
    for model,f,row,names in parts:
        for a in names[1:]:
            scores=[row['summary'][m]['errors'][a] for m in METHODS]
            entries=[f"{s['mae']:.4f} · {s['sign_fraction']:.1%}" for s in scores]
            lines.append(f"| {LABELS[model]} {f} | {a} | {scores[0]['true_delta']:+.4f} | "+' | '.join(entries)+' |')
    lines+=['','SANA 第 0 折的 I3 真实改善为 −0.3554。一阶的平均估计为 −0.0046，二阶的两项修正平均贡献约 +0.0154（均值）与 +0.0485（协方差），'
            '将平均估计推到正值。保留的 64 个方向解释了四个锚点乘积矩阵迹的 89.06%–89.81%。曲率包含特征值倒数，迹占比不能代表保留的曲率占比。'
            '全部八对原生候选比较中，二阶相对一阶使七对的 MAE 上升。','',
            '## 二阶项及数值复核','',
            r'对锚点经验协方差同时加原有岭值 $\rho=(\operatorname{tr}C+\operatorname{tr}R)/(4d)$。以下 $C,R$ 表示加岭后的基线及参考协方差。'
            r'设 $S=R^{1/2}CR^{1/2}=U\Lambda U^T$，$T=R^{1/2}S^{-1/2}R^{1/2}$。'
            r'若 $m$ 为候选均值相对基线的变化，$D$ 为围绕固定锚点基线均值的原始二阶矩变化，候选协方差的变化为 $D-mm^T$。','',
            r'一阶差值为 $2(\mu_B-\mu_R)^Tm+\operatorname{tr}((I-T)D)$。以这两个矩位移计阶，二阶差值另加','',
            r'$$m^TTm+\tfrac12\sum_{ij}\frac{H_{ij}^2}{\sqrt{\lambda_i\lambda_j}(\sqrt{\lambda_i}+\sqrt{\lambda_j})},\qquad H=U^TR^{1/2}DR^{1/2}U.$$','',
            '均值项使用全 2048 维。协方差项只取最大的 64 个特征值和对应特征向量。两个二次型均用不同提示 i ≠ j 的配对内积估计，分母 n(n−1)，避免同提示对角带来的噪声平方。'
            '在固定锚点、独立同分布配对查询下，该 U 统计量对相应的总体二次型无偏。当前历史抽样来自有限查询池且重复抽样相互重叠。'
            '观测到原生候选的协方差修正在 35.9%–57.8% 的抽样中为负，保留了这些值。','',
            '可交换的一维正定例子、均值与协方差同时移动时的中心一阶及二阶差分、显式双重求和、完整五维空间旋转，以及交换两条样本后的负修正均有独立测试。'
            '实际历史特征按原有的另一种矩阵平方根公式重算，一阶逐提示差异最大为 7.89×10⁻¹²，与封存的 I3 一阶 128 行查询均值差异不超过 3.22×10⁻¹³。'
            '基线减自身的三种差值均精确为零。以匹配参考图作诊断候选，其自 FID 的绝对值小于 1.5×10⁻¹²。BF16 与参考自身只作为诊断候选，结果均列于 JSON。','',
            '## 独立的 SANA 输出头检验','',
            '公开 SANA 的 stock、全程静态配对 LS、全程静态速度分布头已经另行登记真实图像实验。'
            '这里在首次新图像搜索前固定了旧 stock400 锚点、两次搜索复用的分层 128 条提示、两个代理及原始 FID 的同分规则。'
            '三个选择都由两次估计的算术平均决定，在相同的独立三臂 FID400 上评价。旧锚点、搜索与确认的 三份清单在 ID 和参考 JPEG 哈希上互斥。'
            '直接选参只使用每次 128 条数据，父研究原本需要每次每臂 400 张，这项回放没有减少其实际 GPU 生成量。独立确认结果写入 prospective_result.json 后才可评判新图像上的效果。','',
            '[历史设计与分层提示](protocol.json) · [双模型选择封存](both_historical_choices.json) · [完整结果](results.json) · [独立检验代码封存](prospective_protocol.json)','',
            '```bash','export CUDA_VISIBLE_DEVICES=\'\' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2',
            'export PYTHONPATH=src:scripts:scripts/fid_research:vendor/deepcompressor',
            '.venv/bin/python scripts/fid_research/second_order_transport_study.py historical',
            '.venv/bin/python -m unittest -v test_second_order_transport test_second_order_transport_public','```','']
    atomic_write_text(OUT/'report.md','\n'.join(lines))


if __name__=='__main__':
    write()
