# 14 开源代码的语义 RSMA 论文搜索

> 调查时间:2026-12-19。方法:web_search 端点故障,改用 GitHub REST API(仓库搜索)、arXiv API、raw README 抓取,共 20+ 次查询。结论先行:**"语义通信 + RSMA"联合仿真的现成开源代码不存在,一篇都没有**;但两端各有成熟开源部件,拼装路径可行。

## 1. 核心结论:联合代码为零

GitHub 仓库搜索直接证据(均为 GitHub Search API 实测):

| 查询词 | 仓库数 | 相关仓库 |
|---|---|---|
| `semantic communication RSMA` | 0 | 无 |
| `semantic` + `RSMA` | 0 | 无 |
| `rate splitting` + `semantic` | 1 | 无关(文本分块库) |
| `semantic` + `rate-splitting` | 0 | 无 |
| `compression ratio allocation` | 0 | 无 |
| `common message selection` | 0 | 无 |
| `sionna` + `RSMA` | 2 | 均为第三方个人项目(见 §4) |

语义通信代码合集 OpenSemanticComm(379★)的 README 中 RSMA/rate-splitting 出现 0 次;RSMA 论文索引库 Internet-of-Vehicles-Code/RSMA(52★)的"Paper with code"栏全部是纯 RSMA 代码,无任何语义条目。语义+RSMA 方向的论文本身也几乎不放代码:下列 8 篇 arXiv 页均无代码链接——Yang 2023《Energy Efficient Semantic Communication over Wireless Networks with Rate Splitting》(arXiv 2301.01987)、Zhao 等《Probabilistic Semantic Communication over Wireless Networks with Rate Splitting》(2403.00434)、Xu 等《Resource Allocation for Green Probabilistic Semantic Communication with RSMA》(2404.00612)、Dizdar & Wang《RSMA for Semantic-Aware Networks: an AoII Perspective》(2312.07159)、Liu & Clerckx《RSMA for Coexistence of Semantic and Bit Communications》(2409.10314)、Gao 等《RSMA-Enabled Adaptive Panoramic Video Semantic Transmission》(2402.16581)、以及 Qin/Yang 组新文《Semantic Feature Multiple Access》(2604.09255)与《Image-Splitting Multiple Access》(2612.21830, WCL)。Zhao 2025《Compression Ratio Allocation》(IEEE-only,arXiv 无)与 Cheng 2024《Common Message Selection》(TWC)同样搜不到任何代码。**"直接把语义 RSMA 论文的代码抄过来"这条路不存在。**

## 2. 语义通信端:可抄的仓库(与 RSMA 无关但能跑)

| 仓库 | 语言/框架 | 实现内容 | 能否直接跑 | 匹配度 |
|---|---|---|---|---|
| [HQXie0910/The-implementations-of-DeepSC](https://github.com/HQXie0910/The-implementations-of-DeepSC)(101★) | Python/TF 2.1 + bert4keras | DeepSC **官方**(一作谢辉强):Transformer 语义编码器+信道编码器、MINE 互信息、europarl 文本、AWGN/瑞利信道、句相似度评估 | 能跑但环境老,需装 TF2.1(约半天) | 高:Shao 2024 用的正是 DeepSC 相似度 ξ(uq,SINR)(06 文档 L31) |
| [13274086/DeepSC](https://github.com/13274086/DeepSC)(235★) | Python/PyTorch + requirements.txt | DeepSC 第三方 PyTorch 复现,流程同上;README 警告 TF/PyTorch 下 λ 表现不同 | 能跑,环境较新 | 高:与我们 Python 栈一致,首选 |
| [SJTU-mxtao/Semantic-Communication-Systems](https://github.com/SJTU-mxtao/Semantic-Communication-Systems)(356★) | Python/PyTorch | "Task-Unaware Transmitter and Dynamic Data"版 DeepSC(TWC 后续) | 能跑 | 中高:动态语义选择,可作进阶 |
| [Zhenzi-Weng/DeepSC-S](https://github.com/Zhenzi-Weng/DeepSC-S)(125★)、[HQXie0910/Lite-DeepSC](https://github.com/HQXie0910/Lite-DeepSC)(60★) | Python | 语音版(原作者 Weng)、轻量版 | 能跑 | 低中:模态不同 |
| [yang-hsiao/OpenSemanticComm](https://github.com/yang-hsiao/OpenSemanticComm)(379★) | 索引 | 语义通信开源论文-代码索引大全 | — | 高:找图/视频/分割语义模型从这里挑 |

注意:DeepSC 全家都是**文本**模态。我们的 V2X 图像/分割场景需把语义编码器换成分割网络(06 文档 Chen 2026 的 SSIM/CD 拟合路线),但"语义质量随 SNR 的评估管线"可以整体复用。

## 3. RSMA 端:可抄的仓库(无语义)

| 仓库 | 语言 | 实现内容 | 匹配度 |
|---|---|---|---|
| [YijieLinaMao/RSMA](https://github.com/YijieLinaMao/RSMA)(87★) | MATLAB | EURASIP JWCN 2018 最佳论文官方代码:1-layer RSMA 下行、线性预编码+SIC | 高:SCA/WMMSE 波束优化参照(08 文档),但 MATLAB 需翻译成 Python |
| [YijieLinaMao/RSMA-low-complexity-MaxMin](https://github.com/YijieLinaMao/RSMA-low-complexity-MaxMin)(49★) | MATLAB | CommLet 2023/TWC 2025 max-min 公平低复杂度算法 | 中:公平性准则可对照 |
| [wuminghui123/DL_RSMA](https://github.com/wuminghui123/DL_RSMA)(52★) | Jupyter | JSAC 2023 官方:深度学习 RSMA(RIS-THz massive MIMO) | 中高:DL 替代 SCA 的思路一致 |
| [thienduchua/RSMA-RIS-DDPG](https://github.com/thienduchua/RSMA-RIS-DDPG)(19★) | Python | JIOT 2023 官方:**DDPG 学 RSMA 资源分配** | 最高:与我们 DRL 资源分配路线同构,Python 直接抄框架 |
| [SunLab-UGA/MBDL-on-RSMA-QoS](https://github.com/SunLab-UGA/MBDL-on-RSMA-QoS)(5★) | Python | TWC 官方:模型驱动 DL 的 QoS-aware RSMA | 高:专业组出品,展开策略与优化结构可借鉴 |
| [Internet-of-Vehicles-Code/RSMA](https://github.com/Internet-of-Vehicles-Code/RSMA)(52★) | 索引 | RSMA 团队/论文/带码论文清单(Clerckx、Mao 等) | 资料库 |

## 4. Sionna / MathWorks / 其余专项核查

- **Sionna(NVIDIA)**:官方仓库无 RSMA 模块。搜 `sionna+RSMA` 仅两个第三方:[GuangyiLiu123/RSMASionnaTest](https://github.com/GuangyiLiu123/RSMASionnaTest)(0★,两用户 MISO BC 的 RSMA/SDMA Monte-Carlo 链路级模拟,含 3GPP TR 38.901 信道估计/相噪图,但单文件 7MB 脚本、无 README、质量风险大)和 Thien-y1502/quantile-polytope-rsma-artifact(复现包)。结论:Sionna 只能当**信道生成器**用,RSMA 层必须自己写。
- **MathWorks File Exchange**:搜索页被反爬拦截(仅 411 字节响应),无法程序化验证;已知 MATLAB RSMA 代码集中在 Mao 的 GitHub,不在 File Exchange。
- **IEEE DataPort**:未检出任何 RSMA+语义数据集/代码。
- **DeepSC 官方开源**:确认存在,即 §2 的 HQXie0910 仓库(作者主页+合集索引双路径)。

## 5. 建议表

| 方案 | 来源 | 能抄什么 | 工作量 | 建议 |
|---|---|---|---|---|
| A. 语义质量函数管线 | 13274086/DeepSC(PyTorch) | 语义编码器、ξ(SNR) 评估、训练循环;编码器可换分割网 | 小(2–3 天) | **必抄**,语义端基座 |
| B. DRL 资源分配框架 | thienduchua/RSMA-RIS-DDPG | DDPG/状态动作设计、RSMA 环境、奖励塑形 | 中(3–5 天) | **推荐抄**,与我们路线同构 |
| C. 模型驱动 DL RSMA | SunLab-UGA/MBDL-on-RSMA-QoS | 展开迭代+DL 混合优化结构、QoS 约束 | 中(3–5 天) | B 的备选,专业组代码更规范 |
| D. RSMA 波束/SCA 参照 | YijieLinaMao/RSMA(MATLAB) | 1-layer RSMA 闭式与 SCA 逻辑,翻译成 Python | 大(5–8 天) | 只当逻辑参考,不整包搬运 |
| E. Sionna 信道 + RSMA 链路 | RSMASionnaTest(0★) | Sionna 3GPP 信道生成、RSMA/SDMA 对照流程 | 大且质量风险高 | 只看思路,不依赖 |
| F. 语义+RSMA 现成代码 | 不存在 | — | — | 放弃该幻想,走 A+B 拼装 |

**总判断**:不存在可整体照搬的语义 RSMA 代码,但"方案 A(语义)+ 方案 B/C(RSMA 资源分配)"拼装即可覆盖毕设全部仿真需求,且每个部件都有可跑的开源起点;RSMA 物理层(公共流/私有流、SIC、γ 分裂)仍需按 08 文档自研。这比"从零写"节省约一半工作量,也符合 06 文档"对照 RSMA/SDMA/NOMA"的主线。
