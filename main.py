from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import xml.etree.ElementTree as ET
# BDD import
from pyeda.inter import exprvar, expr2bdd, expr, bdd2expr
import numpy as np
import time 
import seaborn as sns
from Optimization import max_reachable_marking     # Import thư viện để đọc file khác 
from dd.autoref import BDD
from pulp import LpProblem,LpVariable, LpBinary, lpSum,LpMaximize,LpStatus , value, PULP_CBC_CMD, LpMinimize, LpInteger,LpStatusOptimal
import glob
import matplotlib.pyplot as plt
class Error(Exception):
    pass

# ---------- DATA STRUCTURES ----------
@dataclass
class Place:
    id: str
    name: Optional[str] = None
    initial_marking: int = 0
    incoming: List[str] = field(default_factory=list) 
    outgoing: List[str] = field(default_factory=list)
@dataclass
class Transition:
    id: str
    name: Optional[str] = None
    incoming: List[str] = field(default_factory=list) 
    outgoing: List[str] = field(default_factory=list)
@dataclass
class Arc:
    id: str
    source: str
    target: str
    weight: int = 1
@dataclass
class PetriNet:
    id: Optional[str]
    places: Dict[str, Place]
    transitions: Dict[str, Transition]
    arcs: Dict[str, Arc]

    def summary(self) -> str:
        return (
            f"PetriNet Summary : places={len(self.places)}, "
            f"transitions={len(self.transitions)}, arcs={len(self.arcs)}"
        )
def strip_namespace(elem: ET.Element):
    if elem.tag is None:
        return
    if '}' in elem.tag:
        elem.tag = elem.tag.split('}', 1)[1]
    for child in list(elem):
        strip_namespace(child)

# ---------- Read .PNML file construct (removing brackets etc.) ----------

def parseText(parent: ET.Element, *path_parts: str) -> Optional[str]:
    elem = parent
    for part in path_parts:
        elem = elem.find(part)
        if elem is None:
            return None
    # has text children -> <text>
    if elem is not None and elem.text and elem.text.strip():
        return elem.text.strip()
    # <name><text>child
    child = elem.find('text') if elem is not None else None
    if child is not None and child.text:
        return child.text.strip()
    return None


def parseInteger(s: Optional[str], default: int = 1) -> int:
    if s is None:
        return default
    try:
        return int(s.strip())
    except ValueError:
        return default


# ---------- Main PNML parsing function ----------

def parsePNML(path: str, require_1safe: bool = True) -> PetriNet:
    tree = ET.parse(path)
    root = tree.getroot()
    #remove namespaces for simpler access
    strip_namespace(root)
    # Find net element (there may be multiple nets; pick the first)
    net_elem = None
    for child in root.findall('net'):
        net_elem = child
        break
    if net_elem is None:
        # sometimes pnml wraps nets directly under root or uses 'pnml' root
        net_elem = root.find('net')
    if net_elem is None:
        raise Error("No <net> element found in PNML file.")

    net_id = net_elem.get('id')

    places: Dict[str, Place] = {}
    transitions: Dict[str, Transition] = {}
    arcs: Dict[str, Arc] = {}

    # Collect places
    for p in net_elem.findall('place'):
        pid = p.get('id')
        if pid is None:
            raise Error("Found <place> no ID.")
        if pid in places:
            raise Error(f"Duplicate place id: {pid}")
        name = parseText(p, 'name', 'text') or parseText(p, 'name')
        im_text = parseText(p, 'initialMarking', 'text') or parseText(p, 'initialMarking') or parseText(p, 'initial-marking')
        initial_marking = parseInteger(im_text, default=0)
        places[pid] = Place(id=pid, name=name, initial_marking=initial_marking)

    # Collect transitions
    for t in net_elem.findall('transition'):
        tid = t.get('id')
        if tid is None:
            raise Error("Found <transition> no ID.")
        if tid in transitions:
            raise Error(f"Duplicate transition id: {tid}")
        name = parseText(t, 'name', 'text') or parseText(t, 'name')
        transitions[tid] = Transition(id=tid, name=name)

    # Collect arcs
    for a in net_elem.findall('arc'):
        aid = a.get('id')
        if aid is None:
            raise Error(f"Found <arc> no ID.")
        if aid in arcs:
            raise Error(f"Duplicate arc id: {aid}")
        source = a.get('source')
        target = a.get('target')
        if source is None or target is None:
            raise Error(f"Arc {aid} no SOURCE/TARGET.")
        # <inscription><text> or <inscription><value>
        weight_text = parseText(a, 'inscription', 'text') or parseText(a, 'inscription') or parseText(a, 'inscription', 'value')
        weight = parseInteger(weight_text, default=1)
        if weight <= 0:
            raise Error(f"Arc {aid} <=0, got {weight}")
        arcs[aid] = Arc(id=aid, source=source, target=target, weight=weight)

    # Validate arcs reference existing nodes
    def node_exists(node_id: str) -> bool:
        return node_id in places or node_id in transitions

    for aid, arc in arcs.items():
        if not node_exists(arc.source):
            raise Error(f"Arc {aid} source '{arc.source}' not found.")
        if not node_exists(arc.target):
            raise Error(f"Arc {aid} target '{arc.target}' not found.")
        # attach arc references to nodes
        if arc.source in places:
            places[arc.source].outgoing.append(aid)
        else:
            transitions[arc.source].outgoing.append(aid)
        if arc.target in places:
            places[arc.target].incoming.append(aid)
        else:
            transitions[arc.target].incoming.append(aid)

    # CHECK FOR ISOLATED NODES
    isolated_nodes = []
    for pid, p in places.items():
        if not p.incoming and not p.outgoing:
            isolated_nodes.append(("place", pid))
    for tid, t in transitions.items():
        if not t.incoming and not t.outgoing:
            isolated_nodes.append(("transition", tid))
    if isolated_nodes:
        msgs = ", ".join([f"{kind} '{nid}'" for kind, nid in isolated_nodes])
        raise Error(f"Isolated nodes found (no arcs): {msgs}")

    # CHECK 1-SAFE CONSTRAINTS
    if require_1safe:
        # initial markings must be 0 or 1
        bad_markings = [(pid, p.initial_marking) for pid, p in places.items() if p.initial_marking not in (0, 1)]
        if bad_markings:
            raise Error(
                "Non-binary initial markings detected: " +
                ", ".join([f"{pid}={val}" for pid, val in bad_markings])
            )
        # arc weights must be 1
        heavy_arcs = [aid for aid, a in arcs.items() if a.weight != 1]
        if heavy_arcs:
            raise Error(
                "Arc weights != 1 detected (violates simple 1-safe requirement): " + ", ".join(heavy_arcs)
            )

    return PetriNet(id=net_id, places=places, transitions=transitions, arcs=arcs)
# ---------- printing -----------
def printPetriNetDetails(net: PetriNet):
    """
    Print details of places, transitions, and arcs in the Petri net.
    """
    print("Places:")
    for p in net.places.values():
        print(f" - {p.id} name={p.name!r} init={p.initial_marking} in={len(p.incoming)} out={len(p.outgoing)}")
    print("Transitions:")
    for t in net.transitions.values():
        print(f" - {t.id} name={t.name!r} in={len(t.incoming)} out={len(t.outgoing)}")
    print("Arcs:")
    for a in net.arcs.values():
        print(f" - {a.id}: {a.source} -> {a.target} weight={a.weight}")
# ---------- BFS - DFS ----------
def compute_reachable_markings(petrinet: PetriNet, dfs: bool = 0):
    """
    Compute reachable markings using BFS (default) or DFS (dfs=True).
    """
    # Precompute input/output place sets for each transition
    pre = {}
    post = {}

    for tid, t in petrinet.transitions.items():
        pre[tid] = set()
        post[tid] = set()
        for aid in t.incoming:
            arc = petrinet.arcs[aid]
            if arc.source in petrinet.places:
                pre[tid].add(arc.source)
        for aid in t.outgoing:
            arc = petrinet.arcs[aid]
            if arc.target in petrinet.places:
                post[tid].add(arc.target)

    # Initial marking
    M0 = frozenset(p for p, pl in petrinet.places.items() if pl.initial_marking > 0)

    visited = set()
    container = [M0] # acts as queue (BFS) or stack (DFS)
    reachable_markings = []             #declare a list to express remarkable markings 

    while container:
        # choose pop method depending on BFS/DFS
        if dfs:
            M = container.pop() # DFS: pop from end
        else:
            M = container.pop(0) # BFS: pop from front

        if M not in visited:
            visited.add(M)
            reachable_markings.append(M)
            for tid in sorted(petrinet.transitions.keys()): # deterministic order
                if all(p in M for p in pre[tid]):
                    new_marking = frozenset((M - pre[tid]) | post[tid])
                    if new_marking not in visited:
                        container.append(new_marking)

    return reachable_markings

def printBFS(net: PetriNet):
    markings = compute_reachable_markings(net, dfs=0)
    print(f"Reachable markings BFS ({len(markings)}):")
    for m in markings:
        print(sorted(m))

def printDFS(net: PetriNet):
    markings = compute_reachable_markings(net, dfs=1)
    print(f"Reachable markings DFS ({len(markings)}):")
    for m in markings:
        print(sorted(m))
# ---------- PARSE ERROR ----------------------
def handleParseErrors(func):
    """
    Decorator to handle PNMLParseError and ET.ParseError exceptions.
    """
    import sys
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Error as e:
            print("PNML parse/validation error:", e, file=sys.stderr)
            sys.exit(2)
        except ET.ParseError as e:
            print("XML parse error:", e, file=sys.stderr)
            sys.exit(3)
    return wrapper
# ---------- Simple CLI-style usage & an example PNML (for testing) ----------


# ---------- BDD SYMBOLIC REACHABILITY  ----------

# --- Help Functions: Variable & Identity Management ---

def _sanitize_var_name(s: str) -> str:
    """Đổi id place thành tên biến hợp lệ cho pyeda."""
    return "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in s)


def create_interleaved_variables(place_ids: List[str]):
    """
    Tạo danh sách biến BDD xen kẽ: p0, q0, p1, q1...
    Giúp tối ưu hóa kích thước BDD khi biểu diễn quan hệ (p <-> q).
    """
    try:
        from pyeda.inter import bddvar
    except ImportError:
        return [], []

    p_vars = []
    q_vars = []
    for pid in place_ids:
        safe_id = _sanitize_var_name(pid)
        # Tạo biến p (current) và q (next)
        p_vars.append(bddvar(f"p_{safe_id}"))
        q_vars.append(bddvar(f"q_{safe_id}"))
    return p_vars, q_vars


def build_global_identity(p_vars: list, q_vars: list):
    """
    Tạo công thức Global Identity: G = AND(p_i <-> q_i) cho tất cả i.
    Để 'khoét lỗ' (smoothing) khi tạo transition relation.
    """
    from pyeda.inter import expr2bdd, expr

    # Bắt đầu với True (Identity cho phép AND)
    identity = expr2bdd(expr(1))

    for p, q in zip(p_vars, q_vars):
        # Logic: p XNOR q <=> (p & q) | (~p & ~q)
        identity &= (p & q) | (~p & ~q)
    return identity


def build_initial_marking_bdd(net: PetriNet, place_ids: List[str], p_vars: list):
    """Chuyển đổi trạng thái ban đầu (Vector M0) sang BDD."""
    from pyeda.inter import expr2bdd, expr

    idx_map = {pid: i for i, pid in enumerate(place_ids)}
    M0_bdd = expr2bdd(expr(1))

    for pid, p_obj in net.places.items():
        var = p_vars[idx_map[pid]]
        if p_obj.initial_marking > 0:
            M0_bdd &= var
        else:
            M0_bdd &= ~var
    return M0_bdd


# --- Help Functions: Transition Logic  ---

def get_affected_indices(net: PetriNet, t: Transition, idx_map: dict):
    """
    Xác định các place chịu ảnh hưởng bởi transition t (Pre-set và Post-set).
    Trả về: (pre_set_ids, post_set_ids, affected_indices_set)
    """
    pre_set = {net.arcs[aid].source for aid in t.incoming if net.arcs[aid].source in net.places}
    post_set = {net.arcs[aid].target for aid in t.outgoing if net.arcs[aid].target in net.places}

    affected_indices = set()
    for pid in pre_set | post_set:
        affected_indices.add(idx_map[pid])

    return pre_set, post_set, affected_indices


def build_active_part(pre_set, post_set, affected_indices, place_ids, p_vars, q_vars, idx_map):
    """
    Xây dựng logic thay đổi trạng thái (Active Part) cho một transition.
    Áp dụng logic CONTACT-FREE cho mạng 1-safe:
    - Enabled khi: Input có token VÀ Output (trừ self-loop) không có token.
    """
    from pyeda.inter import expr2bdd, expr
    bdd_one = expr2bdd(expr(1))

    # Step 1: Enable Condition (Et)
    Et = bdd_one

    # Điều kiện 1: Input places phải CÓ token (p=1)
    for pid in pre_set:
        Et &= p_vars[idx_map[pid]]

    # Điều kiện 2: Output places (trừ self-loop) phải RỖNG (p=0)
    # Logic quan trọng để đảm bảo tính chất 1-safe
    for pid in post_set:
        if pid not in pre_set:
            Et &= ~p_vars[idx_map[pid]]

    # Step 2: Change Logic (Trạng thái tiếp theo q)
    change_part = Et
    for i in affected_indices:
        pid = place_ids[i]
        p = p_vars[i]
        q = q_vars[i]

        if pid in post_set and pid not in pre_set:
            # Token sinh ra: q = 1
            rel = q
        elif pid in pre_set and pid not in post_set:
            # Token mất đi: q = 0 -> ~q
            rel = ~q
        else:
            # Self-loop: Token được tiêu thụ và sinh ra ngay lập tức
            # Giữ nguyên: q = p. (Vì p = 1 do điều kiện Et, nên q = 1)
            rel = (p & q) | (~p & ~q)

        change_part &= rel

    return change_part


def build_all_transition_relations(net: PetriNet, place_ids: List[str], p_vars: list, q_vars: list):
    """
    Hàm tổng hợp: Xây dựng quan hệ chuyển trạng thái cho TẤT CẢ transition.
    TỐI ƯU (Constructive Approach):
    - Thay vì tạo Global Identity to rồi dùng smoothing (rất chậm trên Pure Python),
      ta tính sẵn từng cặp (p_i <-> q_i).
    - Với mỗi transition, ta chỉ AND các cặp (p <-> q) của những place KHÔNG bị ảnh hưởng.
    - Cách này tránh hoàn toàn phép toán smoothing tốn kém.
    """

    from pyeda.inter import expr2bdd, expr

    idx_map = {pid: i for i, pid in enumerate(place_ids)}
    trans_rel_bdd = {}
    bdd_one = expr2bdd(expr(1))

    # Step 1: Pre-compute từng cặp Identity riêng lẻ: eq_i = (p_i <-> q_i)
    # Khi chọn lọc mà ghép lại, không cần smoothing.
    individual_identities = []
    for p, q in zip(p_vars, q_vars):
        # (p & q) | (~p & ~q)
        eq = (p & q) | (~p & ~q)
        individual_identities.append(eq)

    for tid, t in net.transitions.items():
        # Step 2: Lấy thông tin các place bị ảnh hưởng
        pre_set, post_set, affected_indices = get_affected_indices(net, t, idx_map)

        # Nếu transition không nối với place nào (lạ nhưng có thể xảy ra)
        if not affected_indices:
            # Identity giữ nguyên tất cả
            full_identity = bdd_one
            for eq in individual_identities:
                full_identity &= eq
            trans_rel_bdd[tid] = full_identity
            continue

        # Step 3: Tạo phần Tĩnh (Inert Part) - XÂY DỰNG (CONSTRUCTIVE)
        # Chỉ AND các identity của những place KHÔNG nằm trong affected_indices
        inert_part = bdd_one
        for i in range(len(place_ids)):
            if i not in affected_indices:
                inert_part &= individual_identities[i]

        # Step 4: Tạo phần Động (Active Part) - Logic Enable & Change
        # (Hàm build_active_part giữ nguyên logic 1-Safe Contact-Free)
        active_part = build_active_part(pre_set, post_set, affected_indices, place_ids, p_vars, q_vars, idx_map)

        # Step 5: Kết hợp
        trans_rel_bdd[tid] = active_part & inert_part

    return trans_rel_bdd


# --- Help Functions: Traversal Algorithm (Symbolic BFS) ---

def compute_image(Rt, frontier, p_vars, rename_map):
    """
    Tính ảnh (trạng thái tiếp theo) cho MỘT transition Rt từ tập frontier.
    Công thức: exist p. (Rt(p,q) AND Frontier(p)) [rename q->p]
    """
    # Step 1: Lọc các chuyển đổi hợp lệ (Valid transitions)
    valid_trans = Rt & frontier
    if valid_trans.is_zero():
        return None

    # Step 2: Smoothing: Loại bỏ biến p, chỉ giữ lại q
    img_q = valid_trans.smoothing(p_vars)
    if img_q.is_zero():
        return None

    # Step 3: Rename: Đổi tên biến q thành p (để chuẩn bị cho vòng lặp sau)
    img_p = img_q.compose(rename_map)
    return img_p


def run_symbolic_traversal(trans_rel_bdd: dict, M0_bdd, p_vars, q_vars, n_places):
    """
    Vòng lặp tìm điểm bất động (Fixed-Point Iteration).
    Tìm tập Reachable = M0 U Image(M0) U Image(Image(M0)) ...
    """
    from pyeda.inter import expr2bdd, expr

    reached = M0_bdd
    frontier = M0_bdd
    zero_bdd = expr2bdd(expr(0))

    # Map đổi tên biến q->p dùng cho hàm compose
    rename_map = {q_vars[i]: p_vars[i] for i in range(n_places)}

    # Giới hạn an toàn (số trạng thái tối đa là 2^N)
    max_iters = 1 << n_places

    for _ in range(max_iters):
        total_img = zero_bdd

        # Duyệt qua từng transition để tính tập trạng thái kế tiếp
        for tid, Rt in trans_rel_bdd.items():
            img_p = compute_image(Rt, frontier, p_vars, rename_map)
            if img_p:
                total_img |= img_p

        # Chỉ lấy các trạng thái MỚI (chưa từng nằm trong Reached)
        new_states = total_img & ~reached

        # Kiểm tra hội tụ (Fixed Point): Nếu không còn trạng thái mới -> Dừng
        if new_states.is_zero():
            break

        reached |= new_states
        frontier = new_states

    return reached


# --- Main Task 3 Entry Point ---

def compute_reachable_markings_bdd(net: PetriNet):
    """
    Hàm chính Task 3: Điều phối toàn bộ quá trình Symbolic Reachability.
    """
    try:
        from pyeda.inter import bddvar, expr, expr2bdd
    except ImportError as e:
        raise RuntimeError("Cần cài đặt thư viện 'pyeda' để chạy Task 3.") from e

    # Step 1: Chuẩn bị dữ liệu
    place_ids = sorted(net.places.keys())
    n_places = len(place_ids)

    # Step 2: Tạo biến BDD (Interleaved Ordering để tối ưu bộ nhớ)
    p_vars, q_vars = create_interleaved_variables(place_ids)

    # Step 3: Xây dựng Transition Relations (Core Logic)
    trans_rel_bdd = build_all_transition_relations(net, place_ids, p_vars, q_vars)

    # Step 4: Tạo trạng thái ban đầu M0
    M0_bdd = build_initial_marking_bdd(net, place_ids, p_vars)

    # Step 5: Chạy thuật toán duyệt (Traversal)
    final_reached_bdd = run_symbolic_traversal(trans_rel_bdd, M0_bdd, p_vars, q_vars, n_places)

    count = final_reached_bdd.satisfy_count()
    return final_reached_bdd, count, place_ids


def compare_BDD_Explicit(net: PetriNet):
    """
    In kết quả Task 3: số marking reachable tính bằng BDD,
    và so sánh với BFS explicit (thời gian).
    """
    import time

    # BDD-based
    t0 = time.perf_counter()
    try:
        # LƯU Ý: Khối này gọi lại compute_reachable_markings_bdd lần 2!
        bdd, count_bdd, place_order = compute_reachable_markings_bdd(net)
    except RuntimeError as e:
        print("BDD reachability SKIPPED:", e)
        return
    t_bdd = time.perf_counter() - t0

    # Explicit BFS để so sánh
    t1 = time.perf_counter()
    explicit_markings = compute_reachable_markings(net, dfs=0)
    t_explicit = time.perf_counter() - t1

    # “Kích thước” BDD xấp xỉ số node trong đồ thị
    bdd_size = sum(1 for _ in bdd.dfs_preorder())

    print(f"Reachable markings using BDD: {count_bdd}")
    print(f"Reachable markings using explicit BFS: {len(explicit_markings)}")
    print(f"  - BDD nodes (approx. memory): {bdd_size}")
    print(f"  - BDD time: {t_bdd:.6f} s")
    print(f"  - Explicit time (BFS): {t_explicit:.6f} s")

    if count_bdd != len(explicit_markings):
        print(f"WARNING: BDD count ({count_bdd}) và BFS count ({len(explicit_markings)}) không khớp nhau!")
        print("Có thể do logic 1-safe contact-free khác với logic firing thông thường.")


def printBDD(net: PetriNet):
    """
    In kết quả Task 3: Số marking reachable tính bằng BDD
    """
    try:
        # LƯU Ý: Khối này gọi lại compute_reachable_markings_bdd lần 1!
        bdd, count_bdd, place_order = compute_reachable_markings_bdd(net)
    except RuntimeError as e:
        print("BDD reachability SKIPPED:", e)
        return
    bdd_size = sum(1 for _ in bdd.dfs_preorder())
    print(f"Reachable markings BDD: {count_bdd}")
    print(f"BDD nodes (approx. memory): {bdd_size}")

######################################################################
#                    TASK 4 :  DEADLOCK DETECTION  (ILP+BDD)
#######################################################################  
#   TASK 4:     DEADLOCK DETECTION 
def find_Deadlock_detection(net: PetriNet, bdd, place_ids):
    reachable_marking = []
    for tmp_dict in bdd.satisfy_all():
        marking_set = set(pid for pid, val in tmp_dict.items() if val)
        reachable_marking.append(marking_set)

    dead_markings = []
    for marking in reachable_marking:
        enabled = False
        for tid, t in net.transitions.items():
            pre_set = {net.arcs[aid].source for aid in t.incoming if net.arcs[aid].source in net.places}
            post_set = {net.arcs[aid].target for aid in t.outgoing if net.arcs[aid].target in net.places}
            # loại trừ self-loop khi check output
            if all(p in marking for p in pre_set) and all(p not in marking for p in post_set - pre_set):
                enabled = True
                break
        if not enabled:
            dead_markings.append(marking)

    if not dead_markings:
        return None

    # ILP chọn deadlock với số token lớn nhất
    prob = LpProblem("Deadlock_ILP", LpMaximize)
    vars_ILP = {pid: LpVariable(pid, cat=LpBinary) for pid in place_ids}
    prob += lpSum(vars_ILP[pid] for pid in place_ids), "TotalTokens"
   
    for marking in dead_markings:
        for tid, t in net.transitions.items():
            pre_set = [vars_ILP[net.arcs[aid].source] for aid in t.incoming if net.arcs[aid].source in net.places]
            if pre_set:
                prob += lpSum(pre_set) <= len(pre_set) - 1

    prob.solve(PULP_CBC_CMD(msg=0))
    if LpStatus[prob.status] == 'Optimal':
        return {pid: int(vars_ILP[pid].varValue) for pid in place_ids}
    return None
## Running time comparation with such different examples 
def process_pnml_files(pnml_files):     # Thực hiện phân rã file trên nhiều test model khác nhau 
    """
    Xử lý danh sách file PNML, tìm deadlock và đo thời gian.
    Trả về: (file_names, elapsed_times) để vẽ biểu đồ.
    """
    file_names = []
    elapsed_times = []

    for file in pnml_files:
        print(f"\n=== Processing {file} ===")
        try:
            start_time = time.perf_counter()

            net = parsePNML(file, require_1safe=True)                     # tạo PetriNet
            bdd, count_bdd, place_ids = compute_reachable_markings_bdd(net)
            result = find_Deadlock_detection(net, bdd, place_ids)

            end_time = time.perf_counter()
            elapsed = end_time - start_time

            file_names.append(file)
            elapsed_times.append(elapsed)

            if result:
                print("Deadlock found:", result)
            else:
                print("No deadlock detected")

            print(f"Elapsed time: {elapsed:.6f} s")

        except Exception as e:
            print(f"Error processing {file}: {e}")

    return file_names, elapsed_times

def figure_DeadlockTime(file_names, elapsed_times):
    """
    Vẽ biểu đồ thời gian kiểm tra deadlock cho các file PNML.
    """
    sns.set_theme(style="whitegrid")
    
    plt.figure(figsize=(12, 6))
    
    # Vẽ đường nối các điểm với marker đẹp
    plt.plot(file_names, elapsed_times, 
             marker='o', linestyle='-', color='#1f77b4', 
             linewidth=2, markersize=8, markerfacecolor='orange', markeredgewidth=1.5)
    
    # Thêm tiêu đề và nhãn
    plt.title("Deadlock Detection Time per PNML Model", fontsize=16, weight='bold')
    plt.xlabel("PNML Model", fontsize=13)
    plt.ylabel("Execution Time (seconds)", fontsize=13)
    
    # Hiển thị giá trị trên từng điểm
    for i, time in enumerate(elapsed_times):
        plt.text(i, time + max(elapsed_times)*0.01, f"{time:.2f}", 
                 ha='center', va='bottom', fontsize=10, color='black')
    
    # Tinh chỉnh giao diện
    plt.xticks(rotation=45, ha="right", fontsize=11)
    plt.yticks(fontsize=11)
    plt.grid(True, linestyle='--', alpha=0.5)
    
    # Thêm border tinh tế
    for spine in plt.gca().spines.values():
        spine.set_edgecolor('#333333')
        spine.set_linewidth(1.2)
    
    plt.tight_layout()
    plt.show()

@handleParseErrors
def main():
    import argparse
    import sys
    parser = argparse.ArgumentParser()
    parser.add_argument("pnml_file")
    args = parser.parse_args()

    net = parsePNML(args.pnml_file, require_1safe=True)
    # SHOW NUMBERS OF PLACES, TRANSITIONS, ARCS
    print(net.summary())
    # DETAILED PRINT OF NODES TRANSITIONS ARCS
    printPetriNetDetails(net)
    # COMPUTE REACHABLE MARKINGS VIA BFS AND DFS
    printBFS(net)
    printDFS(net)
    
    # === SỬA LỖI NAMEERROR BẰNG CÁCH KHỞI TẠO VÀ GỌI TASK 3 AN TOÀN ===
    bdd = None
    place_ids = None

    # PRINT BDD Compute (TASK 3 CALL 1)
    try:
        # CHẠY TASK 3 VÀ GÁN KẾT QUẢ CHO BIẾN bdd, place_ids
        bdd, count_bdd, place_ids = compute_reachable_markings_bdd(net)
        
        # IN KẾT QUẢ TỪ LẦN CHẠY TASK 3 NÀY
        bdd_size = sum(1 for _ in bdd.dfs_preorder())
        print(f"Reachable markings BDD: {count_bdd}")
        print(f"BDD nodes (approx. memory): {bdd_size}")
    except RuntimeError as e:
        print("BDD reachability SKIPPED:", e, file=sys.stderr)
        return
    except Exception as e:
        print("Error while running printBDD: ", e, file=sys.stderr)
        return
        
    # COMPARE BDD AND EXPLICIT (BFS) (TASK 3 CALL 2 - Cần chỉnh lại để không gọi lần 2)
    # Khối này đang gọi lại Task 3, nhưng vì chúng ta cần so sánh, ta giữ nguyên.
    # Tuy nhiên, cần lưu ý: Khối này KHÔNG LƯU KẾT QUẢ VÀO bdd, place_ids MỚI!
    try:
        compare_BDD_Explicit(net)
    except Exception as e:
        print("Error while running compare_BDD_Explicit: ", e, file=sys.stderr)
     # --- TASK 5: OPTIMIZATION ---
    print("\n--- Task 5: Optimization over Reachable Markings ---")
        # Bổ sung task 5 để có thể khảo sát trên file pnml đc chỉ định   dó là net.pnml 
    # net = parsePNML(net.pnml, require_1safe=True)                    # tạo PetriNet
    # bdd, count_bdd, place_ids = compute_reachable_markings_bdd(net)

    # Vector c_weights mẫu (Giả định 6 places: p1, p11, p2, p3, p8, p9). 
    c_weights = np.array([1, 10, 1, 5, 1, 1])
    
    # LÚC NÀY, biến place_ids (và bdd) ĐÃ ĐƯỢC ĐỊNH NGHĨA và có giá trị từ khối try đầu tiên.
    if place_ids and bdd and len(c_weights) == len(place_ids): # Thêm check 'bdd'
        try:
            marking, value = max_reachable_marking(place_ids, bdd, c_weights)
            
            if marking is not None:
                result_marking = {place_ids[i]: marking[i] for i in range(len(marking))}
                
                c_str = " + ".join([f"{c_weights[i]}*{place_ids[i]}" for i in range(len(place_ids))])
                
                print(f"Objective Function: Maximize {c_str}")
                print(f"Optimal Marking M: {result_marking}")
                print(f"Max Value c^T * M: {value}")
            else:
                print("No reachable marking found (BDD is False).")
        except Exception as e:
            print(f"Error running Task 5 Optimization: {e}", file=sys.stderr)
    else:
        print("Skipping Task 5: BDD or Place IDs not initialized correctly.")

    #----------------------- TASK 4: DEADLOCK DETECTION (ILP+BDD)--------------------------------

    print ('\n---TASK 4: Deadlock detection by ILP + BDD ---')

    # Time start 
    start_time= time.perf_counter()
    deadlock_marking = find_Deadlock_detection (net,bdd,place_ids)
    end_time = time.perf_counter()
    elapsed_time1 =  end_time - start_time           
    #In kết quả deadlock 
    if deadlock_marking:
        print("Deadlock found at places: ")
        print ('[', end =' ')
        print(", ".join(f" {pid}: {deadlock_marking[pid]}" for pid in place_ids),end=' ]\n')
    
    else:
        print("No existing deadlock")
    
  
    print ("Time speed for deadlock detection with ILP+BDD method")
    print(f"  - ILP + BDD : {elapsed_time1:.6f} seconds")
    
    pnml_files = glob.glob("*.pnml")
    file_names, elapsed_times = process_pnml_files(pnml_files)
    figure_DeadlockTime(file_names, elapsed_times)
   #Note: đưa task 5 lên trước tránh tình trạng máy bị deadlock do phải khảo sát trên mô hình x large (29 đỉnh - giữ 15 placeHolder)
if __name__ == "__main__":
    main()
    #to run in terminal: python main.py net.pnml