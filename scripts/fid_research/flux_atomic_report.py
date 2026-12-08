"""Check measured trajectory coverage and report native-path feasibility on FLUX.1-schnell."""
from collections import Counter
from pathlib import Path

import numpy as np

from atomic_metadata import atomic_write_text
import flux_atomic_feasibility as study
from pixart_poll_winner import store_result
from verify_flux_prompt_gain import digest, read, require

OUT=study.OUT


def report():
    plan=read(OUT/'protocol.json')
    data=read(OUT/'cpu.json')
    initial=read(OUT/'protocol_initial.json')
    require(data['protocol']==digest(OUT/'protocol.json') and set(data['layers'])==set(plan['selection'])
            and all(plan[k]==initial[k] for k in plan if k!='sources')
            and [k for k in plan['sources'] if initial['sources'][k]!=plan['sources'][k]]==[study.rel(Path(study.__file__))],
            'Mismatch between the frozen design and analyzed groups')
    keys=['hidden_elements','tile_elements','clipped','ordinary_order_fp32_changed',
          'ordinary_order_bf16_changed','lattice_vs_ascending_bf16_changed']
    families={}
    for n,l in data['layers'].items():
        require(set(l['prompts'])==set(data['split_ids']['heldout']) and len(l['exponents'])==32
                and l['calibration_cap_fraction']<=.25 and all(isinstance(e,int) for e in l['exponents']),
                'Missing calibration bins or held-out prompt')
        fam=study.family(n)
        for pid,r in l['prompts'].items():
            require(r['layer']==n and r['hidden_elements']==4*4*32 and
                    r['tile_elements']==r['hidden_elements']*(24 if r['tile_elements']==512*24 else 96),
                    'Unexpected rank32 reduction dimensions')
            families.setdefault(fam,[]).append(r)
    require(len(families)==12 and all(len(rows)==16 for rows in families.values()), 'Missing early/late capture')
    all_rows=[r for rs in families.values() for r in rs]
    aggregate={k:sum(r[k] for r in all_rows) for k in keys}
    require(all(v==data['summary']['all'][k] for k,v in aggregate.items()),'Coverage count differs')
    lines=['# FLUX.1-schnell 的原生 rank32 归约','',
      '使用已安装的 Nunchaku V2 补丁与保存的 schnell 配置在 meta 设备重建全部 57 个块，并与已部署的 304 个 NVFP4 物理组逐名核对。'
      '每组均使用 BF16 rank32 因子，激活采用 16 个元素一组的 E4M3 尺度。','',
      '| rank32 DOWN 的执行位置 | 单步组数 | 实际路径 |','| --- | ---: | --- |',
      '| 独立输入量化 | 152 | 注意力输出投影和所有 FF 第一层调用模块 quantize。 |',
      '| 融合 QKV 的输入量化 | 76 | 双流图像/文本各有一条 QKV，单流另有一条。每条先调用 proj.quantize，后续 packed GEMM 将 Q/K 的逐头 RMSNorm 与 RoPE 融合。 |',
      '| 前一层 GEMM 的 GELU 后处理 | 76 | 38 条双流 FF、38 条单流 MLP 中，第一层的输出 GEMM 接收第二层 proj_down，并直接写出第二层秩缓冲、量化编码和尺度。第二层调用 forward_quant。 |','',
      '加载器默认选择 FlashAttention-2 处理器，代码调用 PyTorch SDPA；24 个 head 的宽度均为 128。QKV 融合从同一输入计算三组权重；注意力输出仍分别走独立投影。'
      '替换各层 quantize 能到达 228 组。剩余 76 组的 C++ 调度把低秩 UP、GELU、下一层低秩 DOWN 和量化按顺序组合，后者对跨 128 通道分块的 FP32 rank 缓冲调用原子加。'
      '单流把原始 proj_out 拆成 3072 输入的注意力投影与 12288 输入的 FF 投影，在输出端相加。W4A16 自适应归一化投影和 SDPA 属于另外的执行路径。',
      '实测归档包含 304 组的量化检查，以及融合 QKV 与显式归一化的历史硬件误差。新的归约误差统计来自 CPU。'
      ' [物理分组](../../../src/blackwell_quant/flux_fused.py) · [部署数值核对](../../flux_fused_numeric_svd_r32.json) · [供应商 GEMM 分派](../../../vendor/nunchaku/src/kernels/zgemm/gemm_w4a4_launch_impl.cuh) · [原子归约](../../../vendor/nunchaku/src/kernels/zgemm/lora.cuh) · [已安装 wheel 对应文件哈希](protocol.json)','',
      '## 独立提示上的 BF16 激活重放','',
      '12 类投影各取最早和最晚一层。8 条校准提示只用于设定每个 rank 轴的二次幂增益；另外 8 条提示用于下表。每条提示四个去噪步，每步保留四个真实 token 位置。'
      '单流的四个位置有两个文本和两个图像 token。按生产转换步骤将 BF16 DOWN 除以 BF16 smooth 后舍入，再打包并验证往返。'
      '每个 128 通道分块按 8 个 K=16 子乘积模拟 BF16 输入 MMA 的 FP32 累加。比较正序、逆序与四个固定随机顺序。'
      '格点方案对每个分块在 2⁻¹² 格点上作最近偶数舍入并限幅，使所有顺序均得出相同 FP32 和。','',
      '| 来源 | 留出分块值 | 改序后 FP32 有变化 | 转 BF16 后仍有变化 | 格点对普通正序的 BF16 差异 | 最大逐提示低秩输出相对 RMS |',
      '| --- | ---: | ---: | ---: | ---: | ---: |']
    for role,label in [('standalone_quantize','独立输入量化'),('qkv_calls_standalone_quantize','融合 QKV 输入'),
                       ('fused_gelu_gemm_epilogue','融合 FF 后处理的教师输入'),('all','全部 24 组')]:
        s=data['summary'][role]
        lines.append(f"| {label} | {s['tile_elements']:,} | {s['ordinary_order_fp32_changed']:,} | "
            f"{s['ordinary_order_bf16_changed']} | {s['lattice_vs_ascending_bf16_changed']:,} | "
            f"{100*s['max_relative_rms_lowrank_output']:.4f}% |")
    s=data['summary']['all']
    lines.extend(['',f"全部 {s['tile_elements']:,} 个分块值均在限幅范围内，观测最大绝对值占上限 {s['max_cap_fraction']:.3f}。"
           f"最大相对 RMS 出现在 {s['worst_site']}。误差以该组低秩分支的输出为分母。"
           '融合 FF 第二层的输入来自 BF16 教师轨迹上的 GELU，原生前一层融合后处理的实际中间值还需硬件核对。'
           '这些层级测量没有分解端到端生成差异的来源，也没有测量图像 FID。'
           ' [逐组逐提示数值](cpu.json) · [测量代码](../../../scripts/fid_research/flux_atomic_feasibility.py)','',
           '## RTX 5090 微测','',
           '在第一双流块，对 256 个已捕获 token 检查 QKV 的原版、格点和固定顺序 DOWN，检验 FP4 编码、E4M3 尺度和硬件单分块屏蔽参考。'
           '继续固定第一层 FF 的三个量化输入，在同一原生 GEMM 上请求保存 BF16 GELU 输出并取消其下一层原子 DOWN，用固定顺序乘积生成第二层秩缓冲。'
           '微测记录原版和替代路径的重复位差、输出误差和交错耗时。后续跨进程的整模型同提示图像复验和普通推理计时，才能支持端到端可复现性或速度的判断。'
           ' [硬件协议](hardware_protocol.json) · [微测程序](../../../scripts/fid_research/flux_atomic_microprobe.py)','',
           '首次 CPU 预检在读取单流投影截取区间时遇到 PyTorch 元组与已登记 JSON 数组的表示差异。修正只将两边的序列统一为 JSON 类型；两版的组、采样、数学方法及所有其他源代码绑定相同。'
           ' [初版预登记](protocol_initial.json) · [实际执行协议](protocol.json)'])
    if (OUT/'hardware.json').exists():
        hw=read(OUT/'hardware.json')
        require(hw['protocol']==digest(OUT/'hardware_protocol.json'),'Hardware protocol differs')
        lines+=['','### 微测结果','',f"QKV 格点整数参考中有 {hw['qkv']['tile_oracle']['clipped_words']} 个硬件分块值被限幅。"
               f"固定与格点 QKV 的逐词重复结果分别为 {hw['qkv']['repeated_exact']['fixed']}、{hw['qkv']['repeated_exact']['lattice']}。"
               f"显式保存 BF16 GELU 的后处理保留量化字节且重复一致为 {hw['gelu']['matched_codes_scales_and_repeatable']}。",
               '','| 256 个捕获 token 的子图 | 方法 | 三次预热后十次调用的中位微秒 |','| --- | --- | ---: |']
        for key in ('qkv','gelu'):
            for k,m in hw[key]['timing']['median_us'].items():
                lines.append(f'| {key} | {k} | {m:.2f} |')
        lines+=['','FF 比较复用第一层量化结果，QKV 时间止于归一化前。 [硬件原始样本与完整缓冲对照](hardware.json)']
    atomic_write_text(OUT/'README.md','\n'.join(lines)+'\n')


if __name__=='__main__':
    report()
