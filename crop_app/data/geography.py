"""
geography.py
------------
Static reference data used to build the dataset:
  * every Indian state (28) and every mainland-Chinese province-level region (31)
  * 2-3 representative districts / prefectures per state
  * the crops grown in each state
  * baseline climate (annual temperature, humidity, rainfall) and dominant soil

NOTE: these numbers are approximate climatology values meant for a learning
project. Replace them with official data (IMD / ICRISAT / data.gov.in for India,
China Meteorological Administration / NBS Yearbook for China) when you have it.
"""

# soil_type -> (pH, organic carbon %, available nitrogen kg/ha)
SOIL = {
    "Alluvial": (7.5, 0.55, 230),
    "Black (Vertisol)": (7.9, 0.50, 200),
    "Red": (6.2, 0.45, 170),
    "Laterite": (5.6, 0.60, 160),
    "Mountain/Forest": (6.0, 1.20, 280),
    "Desert/Arid": (8.2, 0.25, 110),
    "Fluvo-aquic": (7.7, 0.95, 190),
    "Chernozem": (6.8, 2.80, 320),
    "Paddy soil": (6.6, 1.40, 240),
    "Red/Yellow": (5.3, 1.00, 180),
    "Purple": (7.0, 1.10, 200),
    "Loess": (8.0, 0.80, 150),
    "Brown/Cinnamon": (7.3, 1.05, 190),
    "Plateau/Alpine": (7.8, 1.00, 140),
    "Gray desert": (8.3, 0.50, 120),
}

# crop -> parameters used by the data generator
#   opt_t / sd_t : optimum growing-season temperature (C) and tolerance
#   y_india / y_china : reference yield (t/ha) around the year 2010
#   rain_opt : annual rainfall (mm) the crop likes
#   season : +1 = summer/monsoon crop, negative = winter crop (India),
#            china_season overrides it for China
CROPS = {
    "Rice":      dict(opt_t=27, sd_t=4.5, y_india=3.0,  y_china=6.7,  rain_opt=1400, season=0.9,  china_season=0.9),
    "Wheat":     dict(opt_t=16, sd_t=5.0, y_india=3.2,  y_china=5.6,  rain_opt=600,  season=-0.9, china_season=0.1),
    "Maize":     dict(opt_t=24, sd_t=5.0, y_india=2.9,  y_china=6.3,  rain_opt=900,  season=0.9,  china_season=0.9),
    "Cotton":    dict(opt_t=27, sd_t=4.0, y_india=0.45, y_china=1.8,  rain_opt=700,  season=0.9,  china_season=0.9),
    "Sugarcane": dict(opt_t=28, sd_t=5.0, y_india=70.0, y_china=75.0, rain_opt=1500, season=0.7,  china_season=0.7),
    "Soybean":   dict(opt_t=25, sd_t=4.0, y_india=1.0,  y_china=1.9,  rain_opt=800,  season=0.9,  china_season=0.9),
    "Groundnut": dict(opt_t=26, sd_t=4.0, y_india=1.5,  y_china=3.5,  rain_opt=700,  season=0.8,  china_season=0.8),
    "Potato":    dict(opt_t=17, sd_t=4.0, y_india=22.0, y_china=17.0, rain_opt=700,  season=-0.9, china_season=0.3),
    "Rapeseed":  dict(opt_t=15, sd_t=4.0, y_india=1.2,  y_china=2.0,  rain_opt=700,  season=-0.9, china_season=-0.2),
}

# state: t = annual mean temp (C), h = relative humidity %, r = annual rain (mm),
#        amp = summer-minus-annual temperature swing (C)
INDIA = {
    "Andhra Pradesh": dict(t=28.0, h=70, r=940, amp=3.5, soil="Red", crops=["Rice", "Groundnut", "Cotton", "Maize"], districts=["Guntur", "Krishna", "Kurnool"]),
    "Arunachal Pradesh": dict(t=19.0, h=82, r=2800, amp=4.0, soil="Mountain/Forest", crops=["Rice", "Maize", "Potato"], districts=["Papum Pare", "Lohit", "East Siang"]),
    "Assam": dict(t=24.0, h=82, r=2300, amp=3.5, soil="Alluvial", crops=["Rice", "Potato", "Rapeseed"], districts=["Nagaon", "Barpeta", "Dibrugarh"]),
    "Bihar": dict(t=25.5, h=70, r=1200, amp=5.0, soil="Alluvial", crops=["Rice", "Wheat", "Maize", "Potato"], districts=["Patna", "Gaya", "Muzaffarpur"]),
    "Chhattisgarh": dict(t=26.0, h=68, r=1300, amp=4.5, soil="Red", crops=["Rice", "Maize", "Soybean"], districts=["Raipur", "Durg", "Bilaspur"]),
    "Goa": dict(t=27.0, h=80, r=3000, amp=2.5, soil="Laterite", crops=["Rice", "Groundnut"], districts=["North Goa", "South Goa"]),
    "Gujarat": dict(t=26.5, h=60, r=800, amp=4.5, soil="Black (Vertisol)", crops=["Cotton", "Groundnut", "Wheat", "Rice"], districts=["Rajkot", "Surat", "Junagadh"]),
    "Haryana": dict(t=25.0, h=60, r=550, amp=7.0, soil="Alluvial", crops=["Wheat", "Rice", "Cotton", "Rapeseed"], districts=["Karnal", "Hisar", "Sirsa"]),
    "Himachal Pradesh": dict(t=14.0, h=65, r=1100, amp=8.0, soil="Mountain/Forest", crops=["Wheat", "Maize", "Potato"], districts=["Kangra", "Mandi", "Shimla"]),
    "Jharkhand": dict(t=25.0, h=68, r=1300, amp=5.0, soil="Red", crops=["Rice", "Maize", "Wheat", "Potato"], districts=["Ranchi", "Hazaribagh", "East Singhbhum"]),
    "Karnataka": dict(t=25.5, h=66, r=1150, amp=3.0, soil="Red", crops=["Rice", "Maize", "Sugarcane", "Cotton", "Groundnut"], districts=["Belagavi", "Mysuru", "Raichur"]),
    "Kerala": dict(t=27.0, h=80, r=3000, amp=1.5, soil="Laterite", crops=["Rice", "Groundnut"], districts=["Palakkad", "Alappuzha", "Thrissur"]),
    "Madhya Pradesh": dict(t=25.5, h=60, r=1000, amp=5.5, soil="Black (Vertisol)", crops=["Wheat", "Soybean", "Rice", "Maize", "Rapeseed"], districts=["Indore", "Sehore", "Jabalpur"]),
    "Maharashtra": dict(t=26.5, h=62, r=1100, amp=4.0, soil="Black (Vertisol)", crops=["Cotton", "Soybean", "Sugarcane", "Rice", "Maize"], districts=["Nagpur", "Pune", "Kolhapur"]),
    "Manipur": dict(t=19.5, h=78, r=1500, amp=4.0, soil="Mountain/Forest", crops=["Rice", "Maize", "Potato"], districts=["Imphal West", "Thoubal", "Bishnupur"]),
    "Meghalaya": dict(t=20.0, h=82, r=3000, amp=4.0, soil="Mountain/Forest", crops=["Rice", "Potato", "Maize"], districts=["East Khasi Hills", "West Garo Hills", "Ri-Bhoi"]),
    "Mizoram": dict(t=21.5, h=80, r=2500, amp=3.5, soil="Mountain/Forest", crops=["Rice", "Maize"], districts=["Aizawl", "Champhai", "Kolasib"]),
    "Nagaland": dict(t=21.0, h=80, r=2000, amp=4.0, soil="Mountain/Forest", crops=["Rice", "Maize", "Potato"], districts=["Dimapur", "Kohima", "Mokokchung"]),
    "Odisha": dict(t=27.0, h=72, r=1500, amp=3.5, soil="Red", crops=["Rice", "Groundnut", "Potato", "Maize"], districts=["Cuttack", "Bargarh", "Ganjam"]),
    "Punjab": dict(t=24.0, h=62, r=650, amp=7.5, soil="Alluvial", crops=["Wheat", "Rice", "Cotton", "Maize", "Potato"], districts=["Ludhiana", "Amritsar", "Bathinda"]),
    "Rajasthan": dict(t=26.5, h=50, r=550, amp=6.0, soil="Desert/Arid", crops=["Wheat", "Rapeseed", "Maize", "Groundnut"], districts=["Jaipur", "Bharatpur", "Sri Ganganagar"]),
    "Sikkim": dict(t=15.0, h=80, r=2800, amp=5.0, soil="Mountain/Forest", crops=["Rice", "Maize", "Potato"], districts=["East Sikkim", "West Sikkim", "South Sikkim"]),
    "Tamil Nadu": dict(t=28.5, h=72, r=950, amp=2.5, soil="Red", crops=["Rice", "Groundnut", "Sugarcane", "Cotton", "Maize"], districts=["Thanjavur", "Erode", "Coimbatore"]),
    "Telangana": dict(t=27.5, h=62, r=900, amp=4.0, soil="Red", crops=["Rice", "Cotton", "Maize", "Soybean"], districts=["Warangal", "Nizamabad", "Karimnagar"]),
    "Tripura": dict(t=24.5, h=82, r=2200, amp=3.0, soil="Laterite", crops=["Rice", "Potato"], districts=["West Tripura", "South Tripura", "Dhalai"]),
    "Uttar Pradesh": dict(t=25.0, h=65, r=950, amp=6.5, soil="Alluvial", crops=["Wheat", "Rice", "Sugarcane", "Potato", "Maize", "Rapeseed"], districts=["Meerut", "Lucknow", "Gorakhpur"]),
    "Uttarakhand": dict(t=18.0, h=68, r=1500, amp=7.0, soil="Mountain/Forest", crops=["Wheat", "Rice", "Sugarcane", "Potato"], districts=["Haridwar", "Udham Singh Nagar", "Dehradun"]),
    "West Bengal": dict(t=26.5, h=78, r=1750, amp=3.5, soil="Alluvial", crops=["Rice", "Potato", "Rapeseed", "Maize"], districts=["Purba Bardhaman", "Hooghly", "Murshidabad"]),
}

CHINA = {
    "Beijing": dict(t=12.9, h=56, r=570, amp=14.0, soil="Brown/Cinnamon", crops=["Maize", "Wheat", "Potato"], districts=["Shunyi", "Daxing"]),
    "Tianjin": dict(t=13.0, h=60, r=550, amp=14.0, soil="Fluvo-aquic", crops=["Maize", "Rice", "Wheat"], districts=["Jinghai", "Baodi"]),
    "Hebei": dict(t=12.5, h=58, r=500, amp=14.0, soil="Fluvo-aquic", crops=["Wheat", "Maize", "Cotton", "Potato"], districts=["Shijiazhuang", "Handan"]),
    "Shanxi": dict(t=10.0, h=55, r=450, amp=14.0, soil="Loess", crops=["Wheat", "Maize", "Potato"], districts=["Yuncheng", "Taiyuan"]),
    "Inner Mongolia": dict(t=6.0, h=50, r=300, amp=15.0, soil="Brown/Cinnamon", crops=["Maize", "Wheat", "Potato", "Soybean"], districts=["Hohhot", "Chifeng"]),
    "Liaoning": dict(t=9.5, h=62, r=650, amp=15.0, soil="Brown/Cinnamon", crops=["Maize", "Rice", "Soybean", "Groundnut"], districts=["Shenyang", "Jinzhou"]),
    "Jilin": dict(t=6.0, h=64, r=600, amp=16.0, soil="Chernozem", crops=["Maize", "Rice", "Soybean"], districts=["Changchun", "Songyuan"]),
    "Heilongjiang": dict(t=3.5, h=66, r=550, amp=17.0, soil="Chernozem", crops=["Maize", "Rice", "Soybean", "Wheat"], districts=["Harbin", "Qiqihar"]),
    "Shanghai": dict(t=17.0, h=76, r=1200, amp=12.0, soil="Paddy soil", crops=["Rice", "Rapeseed"], districts=["Chongming", "Qingpu"]),
    "Jiangsu": dict(t=15.5, h=75, r=1000, amp=12.0, soil="Paddy soil", crops=["Rice", "Wheat", "Maize", "Cotton", "Rapeseed"], districts=["Yancheng", "Xuzhou"]),
    "Zhejiang": dict(t=17.0, h=77, r=1500, amp=10.0, soil="Red/Yellow", crops=["Rice", "Rapeseed", "Potato"], districts=["Jiaxing", "Hangzhou"]),
    "Anhui": dict(t=16.0, h=75, r=1200, amp=12.0, soil="Paddy soil", crops=["Rice", "Wheat", "Rapeseed", "Cotton", "Soybean"], districts=["Fuyang", "Hefei"]),
    "Fujian": dict(t=19.5, h=78, r=1600, amp=8.0, soil="Red/Yellow", crops=["Rice", "Potato", "Groundnut"], districts=["Nanping", "Zhangzhou"]),
    "Jiangxi": dict(t=18.0, h=77, r=1700, amp=10.0, soil="Red/Yellow", crops=["Rice", "Rapeseed", "Groundnut"], districts=["Nanchang", "Shangrao"]),
    "Shandong": dict(t=13.5, h=64, r=650, amp=14.0, soil="Brown/Cinnamon", crops=["Wheat", "Maize", "Cotton", "Groundnut", "Potato"], districts=["Weifang", "Heze"]),
    "Henan": dict(t=14.5, h=66, r=750, amp=13.0, soil="Fluvo-aquic", crops=["Wheat", "Maize", "Rice", "Groundnut", "Soybean"], districts=["Zhoukou", "Zhumadian"]),
    "Hubei": dict(t=16.5, h=75, r=1200, amp=12.0, soil="Paddy soil", crops=["Rice", "Wheat", "Rapeseed", "Cotton", "Maize"], districts=["Jingzhou", "Xiangyang"]),
    "Hunan": dict(t=17.0, h=78, r=1400, amp=11.0, soil="Red/Yellow", crops=["Rice", "Rapeseed", "Maize", "Cotton"], districts=["Changde", "Hengyang"]),
    "Guangdong": dict(t=22.0, h=78, r=1800, amp=6.0, soil="Red/Yellow", crops=["Rice", "Groundnut", "Sugarcane"], districts=["Zhanjiang", "Maoming"]),
    "Guangxi": dict(t=21.0, h=77, r=1500, amp=7.0, soil="Red/Yellow", crops=["Rice", "Sugarcane", "Maize", "Groundnut"], districts=["Chongzuo", "Nanning"]),
    "Hainan": dict(t=24.5, h=82, r=1800, amp=4.0, soil="Laterite", crops=["Rice", "Sugarcane"], districts=["Haikou", "Sanya"]),
    "Chongqing": dict(t=17.5, h=78, r=1100, amp=11.0, soil="Purple", crops=["Rice", "Maize", "Rapeseed", "Potato"], districts=["Wanzhou", "Hechuan"]),
    "Sichuan": dict(t=16.0, h=74, r=1000, amp=10.0, soil="Purple", crops=["Rice", "Wheat", "Maize", "Rapeseed", "Potato"], districts=["Chengdu", "Nanchong"]),
    "Guizhou": dict(t=15.5, h=79, r=1100, amp=8.0, soil="Red/Yellow", crops=["Rice", "Maize", "Rapeseed", "Potato"], districts=["Zunyi", "Bijie"]),
    "Yunnan": dict(t=16.0, h=72, r=1000, amp=6.0, soil="Red/Yellow", crops=["Rice", "Maize", "Sugarcane", "Potato"], districts=["Qujing", "Dehong"]),
    "Tibet": dict(t=5.0, h=40, r=450, amp=8.0, soil="Plateau/Alpine", crops=["Wheat", "Rapeseed", "Potato"], districts=["Shigatse", "Lhasa"]),
    "Shaanxi": dict(t=12.5, h=60, r=600, amp=14.0, soil="Loess", crops=["Wheat", "Maize", "Potato", "Rapeseed"], districts=["Weinan", "Hanzhong"]),
    "Gansu": dict(t=8.0, h=50, r=400, amp=13.0, soil="Loess", crops=["Wheat", "Maize", "Potato", "Rapeseed"], districts=["Dingxi", "Tianshui"]),
    "Qinghai": dict(t=3.0, h=48, r=380, amp=12.0, soil="Plateau/Alpine", crops=["Wheat", "Rapeseed", "Potato"], districts=["Haidong", "Xining"]),
    "Ningxia": dict(t=9.0, h=48, r=250, amp=15.0, soil="Gray desert", crops=["Wheat", "Rice", "Maize", "Potato"], districts=["Yinchuan", "Wuzhong"]),
    "Xinjiang": dict(t=9.0, h=45, r=150, amp=17.0, soil="Gray desert", crops=["Cotton", "Wheat", "Maize", "Rice"], districts=["Aksu", "Changji"]),
}

COUNTRIES = {"India": INDIA, "China": CHINA}
