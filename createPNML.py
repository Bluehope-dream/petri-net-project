def create_pnml_example(filename, n_places, n_transitions):
    import xml.etree.ElementTree as ET

    pnml = ET.Element('pnml')
    net_elem = ET.SubElement(pnml, 'net', id=filename.split('.')[0], type="http://www.pnml.org/version-2009/grammar/pnml")

    places = []
    transitions = []
    arcs = []

    # Tạo place
    for i in range(1, n_places+1):
        pid = f'p{i}'
        places.append(pid)
        place_elem = ET.SubElement(net_elem, 'place', id=pid)
        name_elem = ET.SubElement(place_elem, 'name')
        text_elem = ET.SubElement(name_elem, 'text')
        text_elem.text = pid
        marking_elem = ET.SubElement(place_elem, 'initialMarking')
        text_mark = ET.SubElement(marking_elem, 'text')
        text_mark.text = '1' if i == 1 else '0'  # ban đầu 1 token ở place đầu tiên

    # Tạo transition
    for i in range(1, n_transitions+1):
        tid = f't{i}'
        transitions.append(tid)
        trans_elem = ET.SubElement(net_elem, 'transition', id=tid)
        name_elem = ET.SubElement(trans_elem, 'name')
        text_elem = ET.SubElement(name_elem, 'text')
        text_elem.text = tid

    # Nối arcs tuyến tính: p1 -> t1 -> p2 -> t2 -> p3 ...
    for i in range(min(n_places, n_transitions)):
        aid1 = f'a_in_{i+1}'
        aid2 = f'a_out_{i+1}'
        arc_elem1 = ET.SubElement(net_elem, 'arc', id=aid1, source=places[i], target=transitions[i])
        insc_elem1 = ET.SubElement(arc_elem1, 'inscription')
        text_elem1 = ET.SubElement(insc_elem1, 'text')
        text_elem1.text = '1'
        arc_elem2 = ET.SubElement(net_elem, 'arc', id=aid2, source=transitions[i], target=places[i+1])
        insc_elem2 = ET.SubElement(arc_elem2, 'inscription')
        text_elem2 = ET.SubElement(insc_elem2, 'text')
        text_elem2.text = '1'

    # Ghi file
    tree = ET.ElementTree(pnml)
    tree.write(filename, encoding='utf-8', xml_declaration=True)
    print(f"Created PNML file: {filename}")

    # Mô hình: small, medium, large, xlarge 
create_pnml_example("small_net.pnml", n_places=3, n_transitions=2)
create_pnml_example("medium_net.pnml", n_places=6, n_transitions=5)
create_pnml_example("large_net.pnml", n_places=10, n_transitions=9)
create_pnml_example("xlarge_net.pnml", n_places=15, n_transitions=14)
    # Dùng mô hình khái quát này để thực hiện so sánh về mặt thời gian chạy của thuật toán 