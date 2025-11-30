import collections
from typing import Tuple, List, Optional
from pyeda.inter import *
import numpy as np

def max_reachable_marking(
    place_ids: List[str], 
    bdd: BinaryDecisionDiagram, 
    c: np.ndarray
) -> Tuple[Optional[List[int]], Optional[float]]: # Đổi Optional[int] thành Optional[float]
    """
    Tìm trạng thái M trong tập bdd (reachable markings) sao cho c^T * M là lớn nhất.
    
    :param place_ids: List tên các vị trí (places), thứ tự phải khớp với thứ tự trong c.
    :param bdd: BDD biểu diễn tập reachable markings.
    :param c: Vector numpy của các trọng số.
    :return: (marking, value) là tuple của trạng thái (list) và giá trị lớn nhất (float), hoặc (None, None).
    """

    # 1. Kiểm tra nếu tập trạng thái rỗng
    if bdd.is_zero():
        return None, None

    max_val = -float('inf')
    best_marking = None

    # Lấy thứ tự và tên biến BDD (từ PyEDA) mà BDD này sử dụng
    # Thứ tự này PHẢI khớp với thứ tự của place_ids và c.
    bdd_vars = bdd.support # PyEDA Variable objects
    
    # Tạo map từ tên biến string (VD: 'p1') sang index trong c
    # Lưu ý: Nếu Task 3 dùng 'p_p1', ta cần map từ 'p_p1' về 'p1' rồi tìm index
    
    # Cách 1: Tối ưu hóa bằng cách duyệt qua tất cả minterm
    # Duyệt qua tất cả các mô hình thỏa mãn (satisfying assignments) của BDD
    for point in bdd.satisfy_all():
        # point là dictionary {Variable(name, index): value}
        
        current_marking = [0] * len(place_ids)
        current_val = 0.0

        # Mappings đã được gán giá trị 0 hoặc 1
        # Sử dụng map để tra cứu nhanh cho các biến đã được gán trong minterm
        point_map = {str(var): val for var, val in point.items()}

        for i, place_name in enumerate(place_ids):
            # Trong Task 3, tên biến BDD có thể là p_p1, p_p2, ...
            # Trong test_Optimization, tên biến là p1, p2, ...
            # Để tổng quát, ta dùng chính place_name, và giả định BDD được tạo từ các biến này (như trong test)
            # Nếu Task 3 dùng 'p_p1', bạn cần sửa 'place_name' thành 'p_' + place_name
            
            # Sử dụng place_name (VD: 'p1')
            var_name_for_bdd = f"p_{place_name}"  # <-- THÊM TIỀN TỐ

            # 3. Xác định giá trị của từng place
            if var_name_for_bdd in point_map:
                # Nếu BDD quy định giá trị cụ thể (0 hoặc 1)
                val = point_map[var_name_for_bdd]
            else:
                # Nếu biến này không xuất hiện (Don't Care)
                # Ta chọn giá trị sao cho c[i] * val là lớn nhất
                val = 1 if c[i] > 0 else 0
            
            current_marking[i] = val
            current_val += val * c[i]

        # 4. Cập nhật kết quả tốt nhất
        if current_val > max_val:
            max_val = current_val
            # Lưu marking dưới dạng list of ints [0, 1, 0]
            best_marking = current_marking

    return best_marking, max_val