import networkx as nw
import heapq
import matplotlib.pyplot as plt


edges = {
    'Acro Seoul Forest' : {
        'Ewha Womans University' : (17, 5),
        'Seoul National University' : (17, 5),
        'SM Entertainment' : (0.194, 60),
        'Galleria Foret' : (0.134, 40)
    },
    'Ewha Womans University' : {
        'Seoul National University' : (15, 5)
    },
    'Galleria Foret': {
        'Nine One Hannam': (5.3, 60)
    },
    'V-Society': {
        'DYAD': (13, 8)
    },
    'Nine One Hannam': {
        'DYAD': (5.9, 10)
    },
    'SM Entertainment': {
        'DYAD': (4.1, 102),
        'V-Society': (12, 95)
    }
}

heuristik = {
    'DYAD': 0,
    'Nine One Hannam': 10,
    'V-Society': 12,
    'Galleria Foret': 50,
    'Acro Seoul Forest': 80,
    'SM Entertainment': 90,
    'Ewha Womans University': 200,
    'Seoul National University': 200
}

k = 0.5 #ini konstanta pengkali jarak_km sehingga satuan nya bisa disamakan secara konsep dengan social cost

def hitung_step_cost(jarak_km, social_cost):
    geographical_cost = jarak_km * 0.5
    return social_cost + geographical_cost

def h(n):
    return heuristik[n]

graf_biaya = {}

for start_node in edges:
    graf_biaya[start_node] = {}
    
    for goal_node in edges[start_node]:
        jarak_km = edges[start_node][goal_node][0]
        social_cost = edges[start_node][goal_node][1]
        
        step_cost = hitung_step_cost(jarak_km, social_cost)
        
        graf_biaya[start_node][goal_node] = step_cost


def brute_force(graph, start, goal):
    semua_jalur = []
    
    def kunjung_hingga_dalam(node, jalur, biaya):
        if node == goal:
            semua_jalur.append((jalur.copy(), biaya))
            return
        if node not in graph:
            return
        for tetangga in graph[node]:
            if tetangga in jalur:
                continue
            jalur.append(tetangga)
            biaya_baru = biaya + graph[node][tetangga]
            kunjung_hingga_dalam(tetangga, jalur, biaya_baru)
            jalur.pop()
    
    kunjung_hingga_dalam(start, [start], 0)
    
    if not semua_jalur:
        return None, None
    
    jalur_terbaik = semua_jalur[0][0]
    biaya_terbaik = semua_jalur[0][1]
    
    for i in range(1, len(semua_jalur)):
        jalur = semua_jalur[i][0]
        biaya = semua_jalur[i][1]
        if biaya < biaya_terbaik:
            biaya_terbaik = biaya
            jalur_terbaik = jalur
    
    return jalur_terbaik, biaya_terbaik


def ucs(graph, start, goal):
    antrian = []
    heapq.heappush(antrian, (0, start, [start]))
    sudah_dikunjungi = {}
    
    while antrian:
        item = heapq.heappop(antrian)
        total_biaya = item[0]
        node_sekarang = item[1]
        jalur = item[2]
        
        if node_sekarang in sudah_dikunjungi:
            if sudah_dikunjungi[node_sekarang] <= total_biaya:
                continue
        sudah_dikunjungi[node_sekarang] = total_biaya
        
        if node_sekarang == goal:
            return jalur, total_biaya
        
        if node_sekarang in graph:
            for tetangga in graph[node_sekarang]:
                biaya_langkah = graph[node_sekarang][tetangga]
                biaya_baru = total_biaya + biaya_langkah
                jalur_baru = jalur + [tetangga]
                heapq.heappush(antrian, (biaya_baru, tetangga, jalur_baru))
    
    return None, float('inf')


def a_star(graph, start, goal, heuristik):
    antrian = []
    heapq.heappush(antrian, (0 + heuristik(start), 0, start, [start]))
    g_terbaik = {}
    
    while antrian:
        item = heapq.heappop(antrian)
        f_cost = item[0]
        g_cost = item[1]
        node_sekarang = item[2]
        jalur = item[3]
        
        if node_sekarang in g_terbaik:
            if g_terbaik[node_sekarang] <= g_cost:
                continue
        g_terbaik[node_sekarang] = g_cost
        
        if node_sekarang == goal:
            return jalur, g_cost
        
        if node_sekarang not in graph:
            continue
        
        for tetangga in graph[node_sekarang]:
            biaya_langkah = graph[node_sekarang][tetangga]
            g_baru = g_cost + biaya_langkah
            f_baru = g_baru + heuristik(tetangga)
            jalur_baru = jalur + [tetangga]
            heapq.heappush(antrian, (f_baru, g_baru, tetangga, jalur_baru))
    
    return None, float('inf')


def a_star(graph, start, goal, heuristik):
    antrian = []
    heapq.heappush(antrian, (heuristik(start), 0, start, [start]))
    g_terbaik = {}  
    
    while antrian:
        item = heapq.heappop(antrian)
        f_cost = item[0]
        g_cost = item[1]
        node_sekarang = item[2]
        jalur = item[3]
        
        if node_sekarang in g_terbaik:
            if g_terbaik[node_sekarang] <= g_cost:
                continue
        g_terbaik[node_sekarang] = g_cost
        
        if node_sekarang == goal:
            return jalur, g_cost
        
        if node_sekarang not in graph:
            continue
        
        for tetangga in graph[node_sekarang]:
            biaya_langkah = graph[node_sekarang][tetangga]
            g_baru = g_cost + biaya_langkah
            f_baru = g_baru + heuristik(tetangga)
            jalur_baru = jalur + [tetangga]
            heapq.heappush(antrian, (f_baru, g_baru, tetangga, jalur_baru))
    
    return None, float('inf')


def ida_star(graph, start, goal, heuristik):
    def dfs_terbatas(node, g_cost, jalur, batas):
        f_cost = g_cost + heuristik(node)
        if f_cost > batas:
            return f_cost, None  
        if node == goal:
            return f_cost, jalur  
        if node not in graph:
            return float('inf'), None
        
        next_batas = float('inf')
        for tetangga in graph[node]:
            if tetangga in jalur:  
                continue
            biaya_langkah = graph[node][tetangga]
            g_baru = g_cost + biaya_langkah
            jalur_baru = jalur + [tetangga]
            hasil, jalur_hasil = dfs_terbatas(tetangga, g_baru, jalur_baru, batas)
            if jalur_hasil is not None:
                return hasil, jalur_hasil
            if hasil < next_batas:
                next_batas = hasil
        return next_batas, None
    
    batas = heuristik(start)
    while True:
        f, jalur = dfs_terbatas(start, 0, [start], batas)
        if jalur is not None:
            total_biaya = 0
            for i in range(len(jalur)-1):
                total_biaya += graph[jalur[i]][jalur[i+1]]
            return jalur, total_biaya
        if f == float('inf'):
            return None, None
        batas = f


start_node = 'Acro Seoul Forest'
goal_node = 'DYAD'

optimal_path, total_cost = ucs(graf_biaya, start_node, goal_node)

print("\n=== HASIL UCS ===")
if optimal_path:
    print(f"Jalur optimal: {' -> '.join(optimal_path)}")
    print(f"Total step cost: {total_cost}")
else:
    print("Tidak ditemukan jalur menuju goal.")


jalur_bf, biaya_bf = brute_force(graf_biaya, start_node, goal_node)

print("\n=== HASIL BRUTE FORCE ===")
if jalur_bf is not None:
    print(f"Jalur optimal: {' -> '.join(jalur_bf)}")
    print(f"Total step cost: {biaya_bf:.3f}")
else:
    print("Tidak ditemukan jalur.")


jalur_a_star, biaya_a_star = a_star(graf_biaya, start_node, goal_node, h)

print("\n=== HASIL A* ===")
if jalur_a_star is not None:
    print(f"Jalur optimal: {' -> '.join(jalur_a_star)}")
    print(f"Total step cost: {biaya_a_star:.3f}")
else:
    print("Tidak ditemukan jalur.")


optimal_path_astar, total_cost_astar = a_star(graf_biaya, start_node, goal_node, h)
print("\n=== HASIL A* ===")
if optimal_path_astar:
    print(f"Jalur optimal: {' -> '.join(optimal_path_astar)}")
    print(f"Total step cost: {total_cost_astar:.3f}")
else:
    print("Tidak ditemukan jalur.")

optimal_path_ida, total_cost_ida = ida_star(graf_biaya, start_node, goal_node, h)

print("\n=== HASIL IDA* ===")
if optimal_path_ida:
    print(f"Jalur optimal: {' -> '.join(optimal_path_ida)}")
    print(f"Total step cost: {total_cost_ida:.3f}")
else:
    print("Tidak ditemukan jalur.")