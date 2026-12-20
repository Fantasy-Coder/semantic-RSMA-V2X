# -*- coding: utf-8 -*-
"""exp_scheduling.py —— 层次 1 纯调度仿真：时效-重要性的 2×2 对照实验。

实验设计（配对实验：四种策略共用同一种子、同一特征流，仅调度器不同）
    维度 1 —— 调度度量：
        U = 时效-重要性联合效用 u_i(t) = v_i·(1 + α·(1 - e^{-λ·age_i(t)}))，动态键
        I = 纯基础重要性 v_i，静态键（对照组：分离"时效感知"这一因素）
    维度 2 —— 数据结构：
        Q = Python heapq 优先级队列（基准实现）
        T = 自实现锦标赛树（完全二叉树数组表示 + 内部节点 lazy 缓存）
    四策略：U-Q / U-T / I-Q / I-T。
    性能指标应按策略族两两一致（配对校验，交叉验证两套结构实现的正确性），
    计算量指标对比数据结构开销——2×2 正是要分离这两个效应。

设计决策的文献依据（正文以 [F#] 引用）：
  [F1] 调度时隙 1 ms：5G NR 最小调度粒度（3GPP TS 38.211 numerology µ=0 时
       1 slot = 1 ms）；车联网 uRLLC 调度文献常取 1 ms 粒度。
  [F2] 特征周期到达、每 100 ms 每用户一批：机械式 LiDAR 典型转速 10 Hz
       （点云/特征更新周期 ≈100 ms），SAE J2735 BSM 广播周期同量级。
  [F3] 时效门限 300 ms：车联网协同感知信息有效服役期文献取 100–500 ms，
       本实验取中值 300 ms——AoI 硬期限（hard deadline），超期特征作废
       并计入过期损失。
  [F4] 到达模型为周期到达（非泊松）：传感器驱动流量是周期采样，而非事件
       驱动的泊松到达——语义感知 V2X 与传统突发流量的关键差异。
  [F5] 时效函数取连续非线性饱和形式 u = v·(1+α·(1-e^{-λ·age}))：非线性
       AoI 惩罚函数（Yates & Kostina 一类工作）的调度友好变形。指数饱和
       保证边际时效增益递减、放大上界为 α，避免线性 AoI 惩罚下"越老越
       无限优先"的饿死病态；α 默认 3.0（扫描 {1,3,5}），λ 默认 0.01/ms
       （扫描 {0.005,0.01,0.02}）。
  [F6] 重要性 v 幂律分布：80% 低价值 U(0.1,0.3)、15% 中 U(0.3,0.7)、
       5% 高 U(0.7,1.0)——语义特征价值服从重尾/幂律（Zipf–Pareto 型）
       分布的常用建模。
  [F7] 信道容量 C(t) = C_base·(1+0.3·sin(2πt/1000)) bits/slot：时变 SNR
       （大尺度衰落 + 多普勒起伏）的一阶谐波简化，周期 1 s；层次 1 不
       建模 MCS/重传/HARQ，容量直接折算为每时隙可传 bits。C_base 默认
       5000（低 SNR 代表值，可扫描下调制造过载区）。
  [F8] 特征原子发送（不可分割）+ 时隙内按优先级 first-fit 贪心装箱：
       语义特征是语义通信的最小语义单元；当期放不下的特征跳过、当期末
       回插，下一时龄继续增长直至 [F3] 门限过期。

计算量口径（跨结构公平，见 Stats）：
    key 比较次数 —— 队列：heapq 元素比较（CountedKey.__lt__ 精确捕获，
    覆盖 heapify/heappush/heappop）；树：内部节点赢家比较（惰性刷新 /
    弹出路径更新 / 结构重建）。两者一一对应、可直接对比。
    另计键求值次数（U 策略每次含一次 exp）与结构操作数
    （heappush+heappop vs 内部节点更新）。

运行：
    python scripts/exp_scheduling.py                          # 默认参数冒烟测试
    python scripts/exp_scheduling.py --sweep alpha=1,3,5      # 参数扫描（笛卡尔积）
    python scripts/exp_scheduling.py --C-base 500 --batch-size 20   # 压力配置
输出：
    <code>/results/exp_scheduling/summary.json        全部运行（含扫描）的指标 + 配对校验
    <code>/results/exp_scheduling/slotlog_<TAG>.csv   逐时隙日志（单次运行时写出）
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import heapq
import itertools
import json
import math
import os
import random
import sys
import time

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DEFAULT = os.path.join(CODE, "results", "exp_scheduling")

STRATEGY_TAGS = ("U-Q", "U-T", "I-Q", "I-T")

CSV_HEADER = ("slot", "cap_bits", "pending_before", "arrivals", "expired",
              "sent_n", "sent_bits", "sent_value", "pending_after",
              "key_cmps", "key_evals", "struct_ops")


# ======================================================================
# 1. 参数与特征模型
# ======================================================================

@dataclasses.dataclass
class SimConfig:
    """层次 1 纯调度仿真参数（文献依据见模块 docstring）。"""

    total_slots: int = 10000      # 总时长 10 s = 10000 × 1 ms [F1]
    batch_period: int = 100        # 特征批到达周期 ms [F2]
    batch_size: int = 10           # 每用户每批特征数（扫描 {5,10,20}）[F6]
    num_users: int = 1             # 层次 1 不分公共/私有流：全部到达汇入同一队列/树
    aoi_threshold: int = 300       # 时效门限 ms：age > 300 → 过期 [F3]
    alpha: float = 3.0             # 时效最大放大倍数（扫描 {1,3,5}）[F5]
    lam: float = 0.01              # 时效增长速率 /ms（扫描 {0.005,0.01,0.02}）[F5]
    c_base: float = 5000.0         # 每时隙基础容量 bits（低 SNR 代表值，扫描）[F7]
    seed: int = 42                 # 配对实验：同种子 → 四策略共用同一特征流


class Feature:
    """语义特征抽象（层次 1 单队列调度，不分公共/私有流）。

    v         基础重要性（幂律采样 [F6]）
    b         编码后大小 bits ~ U(100,1000)（语义特征传输量）
    gen_time  生成时刻（ms 时隙序号，周期到达 [F2][F4]）
    owner     所属用户（层次 1 仅作记录，不参与调度）
    """

    __slots__ = ("seq", "v", "b", "gen_time", "owner")

    def __init__(self, seq: int, v: float, b: int, gen_time: int, owner: int):
        self.seq = seq
        self.v = v
        self.b = b
        self.gen_time = gen_time
        self.owner = owner


def sample_v(rng: random.Random) -> float:
    """[F6] 幂律/重尾重要性：80% 低 U(0.1,0.3)，15% 中 U(0.3,0.7)，5% 高 U(0.7,1.0)。"""
    r = rng.random()
    if r < 0.80:
        return rng.uniform(0.1, 0.3)
    if r < 0.95:
        return rng.uniform(0.3, 0.7)
    return rng.uniform(0.7, 1.0)


def sample_b(rng: random.Random) -> int:
    """特征大小 ~ U(100, 1000) bits（语义编码后的传输量），取整数 bits。"""
    return rng.randint(100, 1000)


def build_feature_stream(cfg: SimConfig):
    """按周期到达模型 [F2][F4] 预生成整条特征流。

    同一 cfg.seed 下四策略共用同一条流——配对实验（paired design），
    使性能差异只能来自调度器而非随机到达序列。
    """
    rng = random.Random(cfg.seed)
    stream = []
    seq = 0
    for t in range(0, cfg.total_slots, cfg.batch_period):
        for user in range(cfg.num_users):
            for _ in range(cfg.batch_size):
                stream.append(Feature(seq, sample_v(rng), sample_b(rng), t, user))
                seq += 1
    return stream


# ======================================================================
# 2. 公共模型：时效-重要性效用 与 信道容量
# ======================================================================

def utility(v: float, gen_time: int, t: int, alpha: float, lam: float) -> float:
    """[F5] 时效-重要性联合效用：
        u_i(t) = v_i · (1 + α · (1 - e^{-λ · age_i(t)}))，age 单位 ms。
    age = 0 时 u = v（退化为纯重要性）；age → ∞ 时放大饱和于 (1+α)·v。
    """
    return v * (1.0 + alpha * (1.0 - math.exp(-lam * (t - gen_time))))


def slot_capacity(t: int, c_base: float) -> float:
    """[F7] 每时隙容量 bits：C(t) = C_base·(1 + 0.3·sin(2πt/1000))。

    t 为 ms 时隙序号 → 正弦周期 1000 ms = 1 s，模拟 SNR 的相干时间级
    波动；层次 1 不建模重传/MCS，容量即当期可传的语义 bits。
    """
    return c_base * (1.0 + 0.3 * math.sin(2.0 * math.pi * t / 1000.0))


# ======================================================================
# 3. 计算量记账
# ======================================================================

class Stats:
    """计算量记账（四策略统一口径，保证 2×2 可比）。

    cmp           key 比较次数：队列 = 堆元素比较（CountedKey.__lt__ 内计数，
                  覆盖 heapify/heappush/heappop）；树 = 内部节点赢家比较
                  （_refresh 惰性刷新 / pop 路径更新 / 结构重建）
    key_evals     优先级键求值次数（U 策略每次含一次 exp；I 策略为静态取值）
    heap_push/pop heapq 调用次数（设计规格：队列侧计算量口径）
    heap_rebuilds heapify 重建次数（U-Q 每时隙重建 + I-Q 过滤后重建）
    node_updates  树内部节点重算次数（设计规格：树侧计算量口径）
    tree_rebuilds 树结构重建次数（到达/过期/回插触发，惰性执行）
    """

    __slots__ = ("cmp", "key_evals", "heap_push", "heap_pop",
                 "heap_rebuilds", "node_updates", "tree_rebuilds")

    def __init__(self):
        self.cmp = 0
        self.key_evals = 0
        self.heap_push = 0
        self.heap_pop = 0
        self.heap_rebuilds = 0
        self.node_updates = 0
        self.tree_rebuilds = 0


class CountedKey:
    """heapq 条目：重载 __lt__ 统计堆元素比较次数。

    CPython 的 _heapq（C 实现）通过富比较（Py_LT）调用 __lt__，因此
    heappush / heappop / heapify 的全部 key 比较都能被捕获——与树的
    内部节点比较计数口径一致，跨结构公平。
    """

    __slots__ = ("key", "feat", "stats")

    def __init__(self, key, feat, stats):
        self.key = key
        self.feat = feat
        self.stats = stats

    def __lt__(self, other):
        self.stats.cmp += 1
        return self.key < other.key


# ======================================================================
# 4. 数据结构 1：优先级队列（heapq，U-Q / I-Q 共用）
# ======================================================================

class QueueFront:
    """优先级队列前端（[设计规格] 用 Python heapq；不用第三方库）。

    U-Q（时效键）：键随 age 变化 → relabel_rebuild() 每时隙重算全部存活
    特征的 u 值并 heapify 重建——这是"队列侧动态键"的基准成本，也正是
    锦标赛树 lazy 缓存所要避免的每时隙 O(n) 开销。
    I-Q（静态键）：v 一次建堆后弹出键即有效（"[设计规格] 一次建堆即可"），
    仅在过期剔除后需 heapify 恢复堆性质。
    """

    def __init__(self, heap_keyfn, stats: Stats, relabel_each_slot: bool):
        self.kf = heap_keyfn            # (feat, t) -> 最小堆键元组（越大越优先）
        self.stats = stats
        self.relabel_each_slot = relabel_each_slot  # U-Q: True（随后会整体重建）
        self.h = []

    def insert(self, feat, t):
        """到达：heappush（比较经 CountedKey.__lt__ 计数）。"""
        self.stats.heap_push += 1
        heapq.heappush(self.h, CountedKey(self.kf(feat, t), feat, self.stats))

    def expire(self, t, threshold):
        """过期清扫 [F3]：age > threshold 的特征移入过期池。

        堆不支持任意位置删除 → 过滤重建是标准做法；若调用方随后会
        relabel_rebuild（U-Q），过滤后跳过 heapify 以免同槽重复重建
        （两次重建合一次，不改变语义：两次之间无人读堆）。
        """
        dead_feats, alive_entries = [], []
        for e in self.h:
            if (t - e.feat.gen_time) > threshold:
                dead_feats.append(e.feat)
            else:
                alive_entries.append(e)
        if dead_feats:
            self.h = alive_entries
            if not self.relabel_each_slot:
                self.stats.heap_rebuilds += 1
                heapq.heapify(self.h)   # I-Q：过滤后恢复堆性质
        return dead_feats

    def relabel_rebuild(self, t):
        """[设计规格·U-Q] 每时隙重算所有存活特征的时效键并重建堆。"""
        if not self.h:
            return
        self.stats.heap_rebuilds += 1
        for e in self.h:
            e.key = self.kf(e.feat, t)  # 重算 u（键求值计数）
        heapq.heapify(self.h)

    def peek(self, t):
        """读堆顶（不弹出，无比较；U-Q 刚重建、I-Q 静态 → 键即当前值）。"""
        return self.h[0].feat if self.h else None

    def pop(self, t):
        self.stats.heap_pop += 1
        return heapq.heappop(self.h).feat

    def size(self):
        return len(self.h)

    def ops_total(self):
        """[设计规格] 队列结构操作数 = heappush + heappop 次数。"""
        return self.stats.heap_push + self.stats.heap_pop


# ======================================================================
# 5. 数据结构 2：锦标赛树（自实现，U-T / I-T 共用）
# ======================================================================

class TournamentTree:
    """锦标赛树（完全二叉树数组表示 + 内部节点 lazy 缓存）。[设计规格]

    - 叶 = 特征槽（叶存 (v_i, gen_time_i) 于 Feature 中，键按需求值）；
      内部节点 = 子树最大键的缓存 (winner_key, leaf_slot)。
    - [设计规格] n 个叶 → 2n-1 个节点（精确匹配，不做 2 的幂填充）：
      节点 i 的孩子为 2i+1 / 2i+2；内部节点下标 [0, n-1)，叶槽下标
      [n-1, 2n-2]（n = 最近一次重建时的存活特征数）。删除/腾空的叶槽
      用哨兵键 NEG=(-inf,) 占位——时间不变 → 缓存永不过期；插入一律
      走 dirty→惰性重建重排，叶槽布局在两次重建之间保持稳定。
    - pop / update(leaf)：删除叶沿根路径 O(log N) 局部更新，每内部节点
      1 次 key 比较（[设计规格] update 沿根路径更新，O(log n)）。
    - get_max：根缓存 O(1) 返回；根缓存时隙戳过期时 _refresh 递归刷新
      （[设计规格] "只在 root 缓存过期时触发局部更新"）。lazy 剪枝：
      (a) 本时隙已刷新的子树直接返回；(b) 全哨兵子树时间不变、永不重算；
      (c) 静态键（I-T）缓存永不过期。
    - 结构变化（插入 / 过期 / 回插）只置 dirty，推迟到下一次查询时一次性
      重建：既保证不在 stale 缓存上做比较（正确性），也把批量结构变化
      摊销成一次 O(N) 重建（效率）。
    """

    NEG = (float("-inf"),)

    def __init__(self, tree_keyfn, stats: Stats, dynamic: bool):
        self.kf = tree_keyfn          # (feat, t) -> 最大堆键元组（越大越优先）
        self.stats = stats
        self.dynamic = dynamic        # True: U-T（键随 t 变化）；False: I-T（静态）
        self.N = 1                    # 叶槽数（2 的幂）
        self.base = 0                 # 首叶下标 = N-1
        self.feats = [None]           # 叶槽数据
        self.alive = [False]          # 叶槽存活标志
        self.win = []                 # 内部节点缓存 [winner_key, leaf_slot]
        self.slot = []                # 内部节点缓存时隙戳
        self.staged = []              # 待插入（结构脏）
        self.alive_count = 0
        self.dirty = True

    # ---------------- 结构维护（惰性） ----------------

    def _rebuild(self):
        """结构重建：存活叶(按下标序) + 暂存 → 重新铺叶并清空内部缓存。

        触发条件：插入/过期/回插（dirty）。清空缓存后由 _refresh 惰性
        填充——重建本身即"叶重排 + 全量比较"，成本全部计入计算量。
        """
        self.stats.tree_rebuilds += 1
        feats = [self.feats[k] for k in range(self.N) if self.alive[k]]
        feats.extend(self.staged)
        self.staged = []
        n = len(feats)
        # [设计规格] n 个叶 → 2n-1 个节点：节点 i 的孩子为 2i+1/2i+2，
        # 内部节点 [0, n-1)，叶槽 [n-1, 2n-2]；n=1 时根即叶（无内部节点）。
        self.N = n
        self.base = n - 1
        self.feats = feats
        self.alive = [True] * n
        self.alive_count = n
        self.win = [None] * (n - 1)
        self.slot = [-1] * (n - 1)
        self.dirty = False

    # ---------------- 键与缓存 ----------------

    def _leaf_winner(self, i, t):
        """叶 i 的赢家：存活 → 按需求键（键求值计数）；空槽/已删 → 哨兵。"""
        k = i - self.base
        if self.alive[k]:
            return (self.kf(self.feats[k], t), k)
        return (self.NEG, None)

    def _node_winner(self, i, t):
        """节点 i 的当前赢家：叶直接求值，内部节点读缓存。"""
        if i >= self.base:
            return self._leaf_winner(i, t)
        return self.win[i]

    def _refresh(self, i, t):
        """刷新子树 i 至时隙 t，返回 (winner_key, leaf_slot)。

        lazy 剪枝（[设计规格] 内部节点存 (u_value, timestamp)）：
        本时隙已刷新 / 静态键 / 全哨兵（时间不变）子树直接返回缓存，
        只重算真正过期的部分——与 U-Q 每时隙全量重建形成对照。
        """
        if i >= self.base:
            return self._leaf_winner(i, t)
        w = self.win[i]
        if w is not None:
            if not self.dynamic or self.slot[i] == t or w[0] is self.NEG:
                return w
        left = self._refresh(2 * i + 1, t)
        right = self._refresh(2 * i + 2, t)
        self.stats.cmp += 1
        self.stats.node_updates += 1
        best = left if left[0] >= right[0] else right
        self.win[i] = best
        self.slot[i] = t
        return best

    def get_max(self, t):
        """查询当前最大键。根缓存命中 O(1)；结构脏则先惰性重建。"""
        if self.dirty:
            self._rebuild()
        if self.alive_count == 0:
            return None
        return self._refresh(0, t)

    # ---------------- 对外接口（与 QueueFront 对齐） ----------------

    def insert(self, feat, t):
        """插入：结构脏标记（惰性重建，见类 docstring）。"""
        self.staged.append(feat)
        self.dirty = True

    def expire(self, t, threshold):
        """过期清扫 [F3]：age > threshold → 移出。

        叶置哨兵 + 置 dirty，下次查询统一重建——避免在 stale 缓存上做
        路径比较（正确性），多次删除摊销为一次重建（比队列逐次过滤重建
        更省，是树在过载区的结构优势之一）。
        """
        removed = []
        if self.staged:
            keep = []
            for f in self.staged:
                (removed if (t - f.gen_time) > threshold else keep).append(f)
            if removed:
                self.staged = keep
                self.dirty = True
        if self.alive_count:
            for k in range(self.N):
                if self.alive[k] and (t - self.feats[k].gen_time) > threshold:
                    self.alive[k] = False
                    self.alive_count -= 1
                    removed.append(self.feats[k])
                    self.dirty = True
        return removed

    def peek(self, t):
        w = self.get_max(t)
        return None if w is None else self.feats[w[1]]

    def pop(self, t):
        """弹出最高优先级叶：置哨兵 + 沿根路径局部更新 O(log N)。

        此刻全树缓存已在 get_max 中刷新至时隙 t（或静态/哨兵缓存本身
        有效），路径上与兄弟子树的比较是安全的——这是 lazy 设计中
        "只在根缓存过期时触发局部更新"的落地位置。
        """
        w = self.get_max(t)
        if w is None:
            return None
        k = w[1]
        feat = self.feats[k]
        self.alive[k] = False
        self.alive_count -= 1
        i = self.base + k
        while i > 0:
            p = (i - 1) >> 1
            left = self._node_winner(2 * p + 1, t)
            right = self._node_winner(2 * p + 2, t)
            self.stats.cmp += 1
            self.stats.node_updates += 1
            self.win[p] = left if left[0] >= right[0] else right
            self.slot[p] = t
            i = p
        return feat

    def size(self):
        return self.alive_count + len(self.staged)

    def ops_total(self):
        """[设计规格] 树结构操作数 = 内部节点更新次数。"""
        return self.stats.node_updates


# ======================================================================
# 6. 仿真主循环（四策略共用，保证配对公平）
# ======================================================================

def run_strategy(tag, stream, cfg: SimConfig):
    """运行单个策略的完整仿真。

    主循环四阶段 [设计规格]：① 到达 → ② 过期 → ③ 调度（填满 C(t)）
    → ④ 跳过项回插。四策略共用同一 stream 与同一主循环语义，唯一差异
    = (调度度量 U/I) × (数据结构 Q/T)。
    返回 (指标 dict, 逐时隙行, 配对校验明细)。
    """
    mode, struct = tag.split("-")
    stats = Stats()

    # ---- 键函数：heapq 为最小堆（取负），树为最大堆，两者互为镜像全序；
    #      seq 全局唯一 → 无平局 → U-Q 与 U-T（及 I-Q 与 I-T）的决策序列
    #      应严格一致（run 后做配对校验，交叉验证两套结构实现等价）。
    if mode == "U":
        def heap_key(f, t):
            u = utility(f.v, f.gen_time, t, cfg.alpha, cfg.lam)
            stats.key_evals += 1
            return (-u, -f.v, f.seq)

        def tree_key(f, t):
            u = utility(f.v, f.gen_time, t, cfg.alpha, cfg.lam)
            stats.key_evals += 1
            return (u, f.v, -f.seq)
    else:
        def heap_key(f, t):
            stats.key_evals += 1
            return (-f.v, f.seq)

        def tree_key(f, t):
            stats.key_evals += 1
            return (f.v, -f.seq)

    if struct == "Q":
        front = QueueFront(heap_key, stats, relabel_each_slot=(mode == "U"))
    else:
        front = TournamentTree(tree_key, stats, dynamic=(mode == "U"))

    sent_pairs = []      # (t, seq)：发送序列（配对校验用）
    delays = []          # 发送时延 ms = 发送时刻 - 生成时刻
    expired_feats = []
    sent_bits = 0.0
    sent_value = 0.0
    cap_sum = 0.0
    pending_sum = 0
    slot_rows = []
    ptr = 0
    n = len(stream)
    t_start = time.perf_counter()

    for t in range(cfg.total_slots):
        c0, e0 = stats.cmp, stats.key_evals
        o0 = front.ops_total()

        # ① 特征到达（周期到达 [F2][F4]）
        arrivals = 0
        while ptr < n and stream[ptr].gen_time <= t:
            front.insert(stream[ptr], t)
            ptr += 1
            arrivals += 1

        # ② 过期清扫（age > 300 ms → 过期池 [F3]）
        dead = front.expire(t, cfg.aoi_threshold)
        expired_feats.extend(dead)
        pend_before = front.size()
        pending_sum += pend_before

        # ③ 调度：按策略优先级取特征，first-fit 填满 C(t) [F7][F8]
        if struct == "Q" and mode == "U":
            front.relabel_rebuild(t)   # U-Q：每时隙重算时效键并重建堆
        cap = slot_capacity(t, cfg.c_base)
        cap_sum += cap
        rem = cap
        s_n, s_bits, s_val = 0, 0, 0.0
        stash = []
        while True:
            f = front.peek(t)
            if f is None:
                break
            if f.b <= rem:             # 原子特征放得下 → 发送
                g = front.pop(t)
                sent_pairs.append((t, g.seq))
                delays.append(t - g.gen_time)
                sent_value += g.v
                sent_bits += g.b
                rem -= g.b
                s_n += 1
                s_bits += g.b
                s_val += g.v
            else:                       # 放不下 → 跳过 [F8]，当期末回插
                stash.append(front.pop(t))
        for f in stash:                 # ④ 回插跳过项（下时隙重新竞争）
            front.insert(f, t)

        slot_rows.append((t, cap, pend_before, arrivals, len(dead),
                          s_n, s_bits, round(s_val, 6), front.size(),
                          stats.cmp - c0, stats.key_evals - e0,
                          front.ops_total() - o0))

    wall_ms = (time.perf_counter() - t_start) * 1000.0

    # ---- 指标汇总 ----
    delays_sorted = sorted(delays)
    total_value = sum(f.v for f in stream)
    total_bits = sum(f.b for f in stream)
    # 按 seq 排序后求和：四策略的过期集合相同但移出顺序不同，
    # 排序后浮点累加顺序一致 → 配对校验可用严格相等。
    exp_value = sum(f.v for f in sorted(expired_feats, key=lambda f: f.seq))
    # 交付/过期按事件序累加、总量按流序累加 → 求差有 ~1e-13 级浮点残差，
    # 属求和顺序伪影，清零以免图表误读（守恒已由计数严格校验）。
    leftover_value = total_value - sent_value - exp_value
    if abs(leftover_value) < 1e-9:
        leftover_value = 0.0
    del_ratio = (sent_value / total_value) if total_value else None
    if del_ratio is not None:
        del_ratio = min(1.0, del_ratio)
    exp_ratio = (exp_value / total_value) if total_value else None

    res = {
        "tag": tag,
        "mode": mode,
        "structure": struct,
        "delivered_value": sent_value,
        "expired_value": exp_value,
        "leftover_value": leftover_value,
        "delivered_count": len(sent_pairs),
        "expired_count": len(expired_feats),
        "leftover_count": front.size(),
        "features_total": n,
        "total_value": total_value,
        "value_delivery_ratio": del_ratio,
        "expiry_loss_ratio": exp_ratio,
        "avg_delay_ms": (sum(delays) / len(delays)) if delays else None,
        "p50_delay_ms": percentile(delays_sorted, 50),
        "p99_delay_ms": percentile(delays_sorted, 99),
        "bits_sent": sent_bits,
        "offered_bits": total_bits,
        "utilization": (sent_bits / cap_sum) if cap_sum else None,
        "mean_pending": pending_sum / cfg.total_slots,
        "key_comparisons": stats.cmp,
        "key_comparisons_per_slot": stats.cmp / cfg.total_slots,
        "key_evaluations": stats.key_evals,
        "key_evaluations_per_slot": stats.key_evals / cfg.total_slots,
        "structure_ops": front.ops_total(),
        "structure_ops_per_slot": front.ops_total() / cfg.total_slots,
        "wall_ms": round(wall_ms, 3),
    }
    if struct == "Q":
        res["heap_ops"] = {"push": stats.heap_push, "pop": stats.heap_pop,
                           "heapify_rebuilds": stats.heap_rebuilds}
    else:
        res["tree_ops"] = {"node_updates": stats.node_updates,
                           "structural_rebuilds": stats.tree_rebuilds}

    # 特征守恒：发送 + 过期 + 期末滞留 = 总数（防御性校验）
    if res["delivered_count"] + res["expired_count"] + res["leftover_count"] != n:
        raise RuntimeError(f"{tag}: 特征守恒校验失败（发送+过期+滞留 != 总数）")

    detail = {"sent_pairs": sent_pairs, "delays": delays}
    return res, slot_rows, detail


def percentile(sorted_xs, p):
    """经验分位数（上取整最近邻）：P99 = 升序第 ceil(0.99n) 个。"""
    if not sorted_xs:
        return None
    i = min(len(sorted_xs) - 1, max(0, math.ceil(p / 100.0 * len(sorted_xs)) - 1))
    return sorted_xs[i]


# ======================================================================
# 7. 配对校验、输出与 CLI
# ======================================================================

def compute_parity(strat, details):
    """配对校验：同策略族（U-Q vs U-T、I-Q vs I-T）应决策序列完全一致。

    这是 2×2 实验的内部正确性证据：数据结构不同（heap vs 树）但 argmax
    语义相同 + 键全序唯一（seq 决胜）→ 发送序列/时延/价值应逐条相等。
    "U vs I" 一致仅为信息性（低载时容量充裕、策略无关，符合预期；
    过载时应分化）。
    """
    def eq(a, b, key):
        return strat[a][key] == strat[b][key]

    ut_ok = (eq("U-Q", "U-T", "delivered_value")
             and eq("U-Q", "U-T", "expired_value")
             and details["U-Q"]["sent_pairs"] == details["U-T"]["sent_pairs"]
             and details["U-Q"]["delays"] == details["U-T"]["delays"])
    it_ok = (eq("I-Q", "I-T", "delivered_value")
             and eq("I-Q", "I-T", "expired_value")
             and details["I-Q"]["sent_pairs"] == details["I-T"]["sent_pairs"]
             and details["I-Q"]["delays"] == details["I-T"]["delays"])
    return {
        "UQ_vs_UT_decision_parity": ut_ok,
        "IQ_vs_IT_decision_parity": it_ok,
        "structural_parity_ok": ut_ok and it_ok,
        "U_vs_I_equivalent_under_this_load": (
            strat["U-Q"]["delivered_value"] == strat["I-Q"]["delivered_value"]
            and strat["U-Q"]["expired_value"] == strat["I-Q"]["expired_value"]),
    }


def write_slotlog(path, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(CSV_HEADER)
        w.writerows(rows)


def parse_sweep(specs, cfg: SimConfig):
    """--sweep key=v1,v2,v3（可重复）→ {字段: [取值]}；运行时取笛卡尔积。

    支持的 key：alpha / lambda / C_base / batch_size / num_users。
    """
    field_of = {"alpha": "alpha", "lambda": "lam", "lam": "lam",
                "C_base": "c_base", "c_base": "c_base", "C-base": "c_base",
                "batch_size": "batch_size", "batch-size": "batch_size",
                "num_users": "num_users", "num-users": "num_users"}
    out = {}
    for s in specs:
        if "=" not in s:
            raise SystemExit(f"--sweep 需为 key=v1,v2,... 形式: {s!r}")
        k, v = s.split("=", 1)
        field = field_of.get(k.strip())
        if field is None:
            raise SystemExit(f"不支持的扫描参数 {k!r}"
                             "（可选 alpha/lambda/C_base/batch_size/num_users）")
        default = getattr(cfg, field)
        vals = []
        for item in v.split(","):
            item = item.strip()
            if not item:
                continue
            vals.append(int(item) if isinstance(default, int) else float(item))
        if not vals:
            raise SystemExit(f"--sweep {k!r} 未解析到取值")
        out[field] = vals
    return out


def print_run(cfg, strat, parity):
    print(f"\n=== 层次1 纯调度仿真 2×2 对照 | alpha={cfg.alpha} lambda={cfg.lam} "
          f"C_base={cfg.c_base} batch={cfg.batch_size} users={cfg.num_users} "
          f"slots={cfg.total_slots} 门限={cfg.aoi_threshold}ms seed={cfg.seed} ===")
    print(f"{'策略':<5}{'交付价值':>10}{'过期损失':>10}{'过期数':>7}{'均时延ms':>10}"
          f"{'P99ms':>7}{'利用率':>8}{'key比较':>10}{'键求值':>9}{'结构ops':>9}")
    for tag in STRATEGY_TAGS:
        r = strat[tag]
        avg = r["avg_delay_ms"] if r["avg_delay_ms"] is not None else 0.0
        p99 = r["p99_delay_ms"] if r["p99_delay_ms"] is not None else 0.0
        util = r["utilization"] if r["utilization"] is not None else 0.0
        print(f"{tag:<5}{r['delivered_value']:>10.3f}{r['expired_value']:>10.3f}"
              f"{r['expired_count']:>7d}{avg:>10.3f}{p99:>7.1f}{util:>8.4f}"
              f"{r['key_comparisons']:>10d}{r['key_evaluations']:>9d}"
              f"{r['structure_ops']:>9d}")
    print(f"配对校验: U-Q≡U-T={parity['UQ_vs_UT_decision_parity']}  "
          f"I-Q≡I-T={parity['IQ_vs_IT_decision_parity']}  "
          f"U≡I(本负载下等价)={parity['U_vs_I_equivalent_under_this_load']}")


def main(argv=None):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    ap = argparse.ArgumentParser(
        description="层次1 纯调度仿真：时效-重要性 2×2 对照实验（U-Q/U-T/I-Q/I-T）")
    ap.add_argument("--alpha", type=float, default=3.0,
                    help="时效最大放大倍数（扫描 {1,3,5}）[F5]")
    ap.add_argument("--lambda", dest="lam", type=float, default=0.01,
                    help="时效增长速率 /ms（扫描 {0.005,0.01,0.02}）[F5]")
    ap.add_argument("--C-base", dest="c_base", type=float, default=5000.0,
                    help="每时隙基础容量 bits（低 SNR 代表值，扫描）[F7]")
    ap.add_argument("--batch-size", type=int, default=10,
                    help="每用户每 100ms 生成特征数（扫描 {5,10,20}）")
    ap.add_argument("--num-users", type=int, default=1,
                    help="用户数（层次1 全部汇入同一队列/树）")
    ap.add_argument("--total-slots", type=int, default=10000,
                    help="总时隙数（1ms/时隙，默认 10 s）")
    ap.add_argument("--batch-period", type=int, default=100,
                    help="特征批到达周期 ms [F2]")
    ap.add_argument("--aoi-threshold", type=int, default=300,
                    help="时效门限 ms（age>该值过期）[F3]")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sweep", action="append", default=[], metavar="KEY=V1,V2,...",
                    help="参数扫描（可重复，笛卡尔积）：--sweep alpha=1,3,5")
    ap.add_argument("--out-dir", default=None,
                    help=f"输出目录（默认 {OUT_DEFAULT}）")
    ap.add_argument("--no-slotlog", action="store_true",
                    help="不写逐时隙 CSV（扫描模式默认不写）")
    args = ap.parse_args(argv)

    cfg = SimConfig(total_slots=args.total_slots, batch_period=args.batch_period,
                    batch_size=args.batch_size, num_users=args.num_users,
                    aoi_threshold=args.aoi_threshold, alpha=args.alpha,
                    lam=args.lam, c_base=args.c_base, seed=args.seed)
    out_dir = args.out_dir or OUT_DEFAULT
    os.makedirs(out_dir, exist_ok=True)

    sweep = parse_sweep(args.sweep, cfg)
    combos = [{}] if not sweep else \
        [dict(zip(sweep, vals)) for vals in itertools.product(*sweep.values())]
    single = len(combos) == 1

    summary = {
        "meta": {
            "experiment": "层次1 纯调度仿真：时效-重要性 2×2 对照（U/I × Q/T）",
            "script": os.path.abspath(__file__),
            "command": " ".join(sys.argv),
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "python": sys.version.split()[0],
            "tags": list(STRATEGY_TAGS),
            "notes": ("配对实验：四策略共用同种子特征流；计算量口径=key比较"
                      "（堆元素比较 vs 树内部节点比较，CountedKey 精确捕获）。"
                      "文献依据 [F1]-[F8] 见脚本 docstring。"),
        },
        "config_default": dataclasses.asdict(cfg),
        "runs": [],
    }

    for rid, over in enumerate(combos):
        c = dataclasses.replace(cfg, **over) if over else cfg
        stream = build_feature_stream(c)
        strat, details, slotrows = {}, {}, {}
        for tag in STRATEGY_TAGS:
            res, rows, det = run_strategy(tag, stream, c)
            strat[tag] = res
            details[tag] = det
            slotrows[tag] = rows
        parity = compute_parity(strat, details)
        if not parity["structural_parity_ok"]:
            raise RuntimeError(f"run {rid}: 配对校验失败（同策略族决策序列不一致）")
        summary["runs"].append({"run_id": rid, "params": dataclasses.asdict(c),
                                "strategies": strat, "parity": parity})
        print_run(c, strat, parity)
        if single and not args.no_slotlog:
            for tag in STRATEGY_TAGS:
                write_slotlog(os.path.join(out_dir, f"slotlog_{tag.replace('-', '')}.csv"),
                              slotrows[tag])

    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as fp:
        json.dump(summary, fp, ensure_ascii=False, indent=2)
    print(f"\n输出目录: {out_dir}  (summary.json"
          + (", slotlog_UQ/UT/IQ/IT.csv" if single and not args.no_slotlog else "")
          + ")")
    return 0


if __name__ == "__main__":
    sys.exit(main())
