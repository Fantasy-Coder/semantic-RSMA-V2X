# 02 语义与 DRL 论文的仿真设计（精读笔记）

> 2026-12-18；只读，未改代码、未 commit。`L` 为 `envs/tmp/pdftext/` 对应 txt 的 1-based 行号。**CoSC**=`Multiuser_Semantic_Communication_With_Concurrent.txt`；**LC**=`LiuClerckx2026_Coexist.txt`；**Chen**=`Chen2026_Coexist.txt`（与 Multi-Modal… 同哈希）；**Shao**=`Semantic-Aware_Spectrum_Sharing_in_Internet_of_Vehicles.txt`（与 Shao2024_Spectrum.txt 同哈希）；**Zhang**=`Zhang2026_UplinkRSMA_DRL.txt`。五篇语义指标分四路：检测 AP（CoSC）、BERT 余弦/语义速率（LC、Shao）、SSIM/Chamfer（Chen）、任务准确率（Zhang）；无 PPL。现状 9 图（5-1a/b 算 2 张）＋11 表（表 4-1、5-1…5-9、§2.7）。

## 1. CoSC（TWC 2026）

- **图表**：§VI（L1159）**8 图 1 表**。Fig 5 AP@0.30/0.50/0.70–SNR（CoSC/CDDM/ADJSCC/数字/去 precoding，ζ=1.3、Nt=100、5 用户，L1202–1206、1238–1239）；Fig 6 SNR=20 dB 可视化；Fig 7 AP–用户数 2–10（含去 attention）；Fig 8 扫 ζ；Fig 9 扫 Nt（正文并称 MSE，SNR=5 dB）；Fig 10 扫扩散 lr；Fig 11 扫信道估计误差 σh=0/0.05/0.1；Fig 12 扫同步误差 ν̄（L1240–1389）。Table I 仅 DNN 结构（L1195）；Fig 1–4 非结果。
- **语义指标**：3D 检测 AP@IoU=0.30/0.50/0.70（L1191–1194）；SNR 靠变 σ 造（L1199–1201），主图约 −9～24 dB（L1215、1307–1309），后段换 Rayleigh 并加 σh、ν̄ 鲁棒性。
- **对照/消融**：CDDM、ADJSCC、数字、CoSC 去 precoding、去 context attention（L1188–1191）；后两者为模块去除，无独立表（L1243–1244、1282–1284）。
- **训练/成本**：无训练收敛图（Fig 9/10 是 Nt、lr 敏感性）；Ttrain=1000、batch=2、lr=0.001，推理 Nt=100/120（L1183–1187、1337–1339）；仅复杂度 O(NtCs)（L1019–1027），无墙钟/硬件。
- **写法**：一图一段，首句结论→点值（高 SNR 比 ADJSCC +8.81/11.99/21.68%，−9 dB +55.96/45.30/14.25%，L1211–1226）→"This is because…"→结论（L1249–1252）；Fig 6 用可视化补数值（L1253–1261）。
- **→我们**：抄"图注写死参数＋点值对比"；没做端到端语义/检测指标，也无 SNR 轴。

## 2. Liu & Clerckx（TCOM 2026）

- **图表**：§IV（L1282–1587）**8 图 0 表**。Fig 11 两用户 rate region（语义率×比特率；三 case ds=90/100/110 m、db=100 m，Nr=2，L1301–1305）；Fig 12a α–R2、12b α–语义率；Fig 13 四语义用户三情形；Fig 14 RSMA vs 固定译码序 scheme1/2 vs NOMA（L1492–1499）；Fig 15 cost2100；Fig 16 语义用户数–比特率；Fig 17 Sth=0.7/0.8/0.9；Fig 18 K=7/8/9。Table I 是引言上下行 RSMA 区别（L286–287），不在仿真节；Fig 2 拟合、Fig 6 收敛属方法节。
- **语义指标**：句相似度 ξ 用 BERT 余弦（L403–414）；语义速率 S=W·I/(K L)·ε(K,ρ)（L416–425）；ε 用 logistic 式(3) 拟合 DeepSC（L457–468），误差 −0.02～0.015（L438–442）；门限 ε≥Sth=0.8（L1317–1325、1514）。不扫 SNR：横轴是语义速率，SNR 内生于功率/距离。
- **对照/消融**：FDMA、NOMA、RSMA、FDMA/RSMA 时分（L1352–1369）；Fig 14 固定译码序是"去灵活拆分"的结构消融（L1492–1499）；另扫 Sth、K、用户数、Rayleigh/cost2100。
- **训练/成本**：无 DRL；SCA Alg1/2 收敛曲线 Fig 6，只用一条随机信道（L956、967–970、1230–1233）；复杂度 O(Ns^4.5 log τ^-1)（Alg1，L977–981）、O(Ns^3.5 log τ^-1)（Alg2，L1243–1247），无实测耗时。
- **写法**：A–E 按主题；先形状后增益（语义率 0.12 处 +14.02/21.44/24.13%，L1482–1485；Sth=0.7 时 +1.42%、0.9 时 +11.13%，L1555–1558；K=7 时 +29.42%，L1582–1585），并直说边界："低语义率不如 FDMA（L1341–1346）""时分才得最大域（L1352–1354）""Nr=4 时几乎变 NOMA（L1518–1522）"。
- **→我们**：抄"显式写何时不占优＋上界/时分"；缺时分上界，Ref+ 是数值参照非理论上界。

## 3. Chen（TCCN 2026，多模态语义–比特共存）

- **图表**：§IV（L896–1441）**11 图 6 表**。Fig 6 reward–epoch；Fig 7/8 换道 CAV1 语义率（时间–速率，叠换道概率；proposed vs 对照）；Fig 9/10 换道 HDV1 比特率；Fig 11 目标–总功率；Fig 12/13 三面板（HDV 比特率、图像语义率、点云语义率）–BS 功率/车辆数；Fig 14 同三面板–车辆数（无换道车、不完美 CSI/多径）；Fig 15 目标–车辆数（两 CSI 设定）；Fig 16 权重 αI–αP 权衡。表 I 训练参数、II 仿真参数、III/IV 语义拟合参数、V 约束违反率、VI 计算时间（L949–956、1001–1004、1099–1100、1381–1382）。
- **语义指标**：图像 SSIM（越大越好）、点云 Chamfer CD（越小越好），拟合 f_i(M_i,γ)=L/(1+e^{−ζ(γ−γM)})+b，按语义符号数 M 与 SNR 在验证集标定（L292–317、1046–1056；Fig 2 L325–336）。"语义率" S_i=ε_i 对点云实为失真，越低越好（L1193–1195）；结果图扫 BS 功率/车辆数，SNR 不单列。
- **对照/消融**：六方案：Proposed（GNN+PPO+MHPN）、GNN+A2C、MLP+PPO、ZF+PPO、Fixed Symbol、WMMSE（L980–1032），逐模块替换/去除；同轨迹、70/30 划分、同信道与参数（L958–960、1033–1040）；表 V 报三类约束违反率 3.78%/1.95%/5.22%（L1123–1127）。
- **训练/成本**：Fig 6 reward–epoch，proposed 约 400 epoch 收敛，GNN+A2C、MLP+PPO 抖动（L1057–1074）；表 I 训练参数；表 VI 实测（U9+RTX 5090+64 GB）：1.1071 ms/slot vs WMMSE 15.1669 ms/slot（L1403–1421）；复杂度 O(Lg(|E|dg+Kdg²)+LhKdh²) 与训练式（L859–891）。
- **写法**：每子图趋势＋机制；三面板联合读（"By jointly examining Figs. 12(a)–(c)"，L1190–1201）指出 Fixed Symbol 语义率略好但比特率大降；主动承认大车辆数 QoS 不满（L1325–1334）；表 VI 单独成段给硬件＋毫秒。
- **→我们**：抄"模块替换矩阵、联合读图、承认违约、时延表"；我们仅 c_min_ok，无运行时间/参数量，无算法对照。

## 4. Shao（IoT-J 2024，车联网频谱共享）

- **图表**：§IV（L1156–1412）**7 图 2 表**。Fig 4 剩余需求–时间（100 ms；SSS/DDQN_without_sc/rand_without_sc 三子图，L1249–1265）；Fig 5 训练奖励曲线（本文、SAC_without_sc、DDPG_with_sc、DDQN_without_sc）；Fig 6 HSSE–语义需求（×530 suts）；Fig 7 SRS–语义需求；Fig 8 HSSE–V2I 功率；Fig 9 HSSE–uq；Fig 10 HSSE–车辆数（L1266–1412）。表 I 系统参数、表 II SAC 参数（L1178–1179、1215–1216）。
- **语义指标**：ξ=BERT 句向量余弦（L565–587）；HSR=W·I/(uqL)·ξ，HSSE=HSR/W=I/(uqL)·ξ（suts/s/Hz，L602–632）；SRS=预算 Tq 内送达有效语义载荷的成功概率（L815–821）。不扫 SNR：ξ=Ψ1(uq,SINR)（L613–620）；扫需求、V2I 功率（默认 23 dBm）、车辆数，Fig 9 单独扫 uq（余图 20；17 bits/word 为反超阈值，L1384–1387）。
- **对照/消融**：SAC_with_sc（本文）、DDPG_with_sc、SAC_without_sc、DDQN_without_sc、rand_without_sc（L1214–1235）；语义层（with/without_sc）与 RL 算法两轴分开；无内部模块消融。
- **训练/成本**：Fig 5 奖励曲线（本文稳且高、SAC_without_sc 稳但低、DDPG 抖、DDQN 慢升，L1276–1294）；每 20 episode 更新环境、前 80% 降探索（L894–901）；无收敛步数/墙钟/复杂度；Fig 4 成功率 100%/100%/75%、响应 3.8 vs 14 ms（−72.9%）（L1254–1260）。
- **写法**：每图趋势→原因→对照；给阈值/反例（>20×530 suts 随机反超 DDQN，L1315–1320；uq<17 时本文才优，L1384–1387）；结论 3 条编号断言（L1419–1431），摘要 15%/7%（L27–28）。
- **→我们**：抄"阈值/反例直写、语义层与算法层分开"；无 bits 对照（ρ=1 未单列）、无成本/复杂度，学习曲线已有。

## 5. Zhang（IEEE CL 2026，上行 RSMA+SAC）

- **图表**：§IV（L385–450）**2 图 2 表**。Fig 3 训练奖励–episode（10 seeds 均值±std 阴影，L400–411）；Fig 4 三面板 average reward：(a) 带宽（Pmax=15 dBm）、(b) 发射功率、(c) 多址方式（K=4，L412–437）；Table I 仿真参数、Table II 复杂度/实时性（K=4–24 的模型规模、训练时间、推理时延，L438–450）。Fig 2 在模型节，是 accuracy–ρ/SNR 曲面（L109–126）。
- **语义指标**：任务准确率 A=a1ρ^a2+a3(1−e^{−a4g})+a5，g=SNR(dB)；GTSRB 上 LM 拟合 R²=0.9947、RMSE=0.0129（L115–126）；性能 Vt=Σ v_{n,t}A_{n,t}（吞吐×准确率加权，L202–213），奖励=Vt（L272–278）。SNR 只作拟合变量；结果扫 B/Pmax/MA（L412–434）。
- **对照/消融**：DDPG、TD3、Non-Semantic（ρ=1）（L391–397）；多址 SubRSMA、NOMA、FDMA、GDS 穷举上界（小规模，L426–434）；同环境同模型只换算法（L388–390）；无逐动作消融。
- **训练/成本**：Fig 3 收敛，10 seeds mean±std；SAC 稳且最高，DDPG/TD3 次优（L400–411）；100 测试 episode×100 步（L418–419）；Python 3.11.4+RTX 4070（L398–399）；在线约 1 ms，Table II <1.1 ms（K=4–24）且 <20 ms 时隙，模型/训练时间随 K 缓增（L441–450）；无 big-O。
- **写法**：Fig 3、4a/4b/4c 各一段，结论先行，再机制（DDPG/TD3 探索不足、早熟），数字少而给工况（1 ms、<1.1 ms、20 ms）；GDS 上界＋复杂度表收尾。
- **→我们**：抄"10 seeds 阴影、每图固定 B/Pmax、复杂度表、上界声明"；我们 4 seeds、无时延/规模表，Ref+ 非上界、无 bits 消融。

## 二、结果叙述模板

1. **一图一段、子图各一句**：首句给结论而非复述轴（CoSC L1202；Chen L1158；Zhang L412–414）；随后"随 X 增/减/饱和"→"This is because…"→例外/上限。
2. **数字=工况＋对象＋差值/倍数＋单位**：CoSC 20 dB 比 CDDM +4.255%（L1224–1226）；Shao 3.8 vs 14 ms、−72.9%（L1257–1260）；Chen 3.78/1.95/5.22%（L1123–1127）；少用"显著"。
3. **联合读图、同口径、负结果照写**：Chen 合并读 12(a)–(c)（L1190–1201）、同轨迹/信道/参数（L1033–1040）；LC 低语义率不如 FDMA（L1341–1346）、Shao 随机大负载反超（L1315–1320）、Chen Fixed Symbol 语义率更好但比特率大降（L1190–1201）与 QoS 不满（L1325–1334）均直写。
4. **表独立成段给测量条件**：Chen 表 VI、Zhang 表 II 给硬件/K/毫秒（L1403–1421、446–450）；默认参数写图注（CoSC L1238–1239；Shao L1352–1376）。

## 三、对本科毕设（Zhao 口径，9 图＋11 表）的建议

**A. 值得抄（零新增实验）**

1. **现有表＝消融矩阵**：12k→24k（训练量）、repair 关/仅评测开/MR（投影，表 5-6/图 5-8）、等功率→β（表 5-9，负）、MRT→W-opt（表 5-4）、mask B0→B1→B2（表 5-5/图 5-6，No-Go）。照 Chen 六方案"换/去哪个模块"（§3）与 LC 固定译码序（§2）在 §5 加小标题定性，不另开图。
2. **图注＝协议；收敛图照 Zhang Fig 3**：写死 n seed×episode、repair、误差棒=seed std、默认线；5-3/5-4/5-7/5-8 统一成 Chen"同轨迹/信道/参数"（§3）与 CoSC"固定 ζ/Nt/用户数"（§1）。Fig 5-2 保留 4 seed 均值±std、12k/24k 与基线；写 `n=4 training seeds` 而非 CI；Zhang 的 10 seeds/100×100 步（L409–419）不借数。
3. **结论先行＋数字＋机制＋边界**：表 5-1 已对；把 §5.3"不能宣称最优 K"、§5.4"车速不敏感"、mask No-Go、β 负写透；Ref+ 叫"数值参照"不叫 upper bound（LC 时分、Zhang GDS 才是上界，§2/§5）。§4.2 明写 c_k 为 Zhao 式(9) 解析语义速率（bps），不是 SSIM/BERT/准确率；引 §1–§5 的 AP/SSIM/CD/准确率对照，不叫"语义相似度"。

**B. 若还能动 1 张表/补 1 个实验**

- 首选**逐动作消融**（全动作、去 a、去 ρ、去 p_c，同 480 步/预算/4 seed）：Chen 六方案（§3）与 Zhang Non-Semantic（§5）说明这是最硬的因果证据；现有 repair/β/mask 是开关级，不能冒充。
- 次选**成本/复杂度表**：照 Zhang Table II、Chen Table VI 列 K、参数量、训练时间、推理 ms、硬件；已有 W 0.58 s/步（`当前状态.md` L33）可入表；DDPG 墙钟未测就写"未测"。11 表满则写 §6.2，不抢结果表。

**C. 没做、不硬补（写 §6.2）**

- **无任务级语义指标/SNR 扫描/CSI 误差/多径**：五篇都落到 AP/SSIM/CD/准确率或 BERT 并验证集标定；我们只有解析 c_k、UMa-NLOS、距离/车速/阴影。仅 CoSC 以 SNR 为主横轴，LC/Shao/Zhang/Chen 也不以 SNR 为轴，可解释为 SNR 由功率/距离/信道内生；但"解析速率≠任务语义"要老实写。
- **无上界/强对照**：LC 时分、Zhang GDS 是上界；Ref+ 只是固定 MRT/p_c 的数值参照；我们缺 ρ=1、TD3/SAC，也缺 LC 式 FDMA/NOMA/time-sharing、Chen 六方案、Shao with/without_sc×4 RL，不应称"优于其他 DRL"。
- **无逐动作消融/独立验证/多 seed/成本**：(p_c,a,ρ) 未拆；24k/repair 在同一 480 步测试集上选定（`论文-第3-6章-Zhao口径.md` §6.2），4 训练 seed；无墙钟/时延/参数量/FLOPs；不把不显著写成显著。

**D. 三件事**：①现有表写成 §5"消融/负结果"；②写实 4 seeds、误差棒、c_k 口径与"未做"；③若还能补 1 实验做逐动作消融，若补 1 表做成本/复杂度，否则只写 §6.2。
