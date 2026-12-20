"""Use exactly the historical IDs and four independent extensions per language."""
import json
from pathlib import Path

import pyarrow.parquet as pq
from transformers import AutoTokenizer

from score import HF, WIKI


ZH = [
    "清晨六点，菜市场的铁门刚刚拉开。卖豆腐的师傅把木板架在两个塑料筐上，用细线把整块豆腐切成大小相近的小方块。旁边有位老人拿着搪瓷碗，问今天是不是还和昨天一样的价钱。师傅笑着点头，又往碗里添了两勺豆浆。等到小学生背着书包从巷口走过，第一锅包子正好出笼。水汽散开以后，街对面的早餐店也亮起了灯。老板娘记得每个老顾客的口味，总能在他们开口之前，把热乎的早饭放在桌上。",
    "问：我周五晚上到武汉，周日下午就要坐高铁离开，只想轻松地走一走，住在哪里方便？答：你可以先确认返程车站，再考虑住在地铁沿线。第一天晚上不必安排太多活动，到酒店放下行李以后，在附近找家小店吃饭就好。周六上午去逛博物馆，下午沿着湖边散步。要是下雨，可以把散步换成看展览。周日最好在住处附近吃早餐，提前留出取行李和进站的时间。热门场馆是否需要预约，请在出发前查看当天的公告。",
    "为方便读者查阅资料，图书馆自下周一起调整开放时间。工作日阅览室开放时间为上午八时至晚上九时，周末延长至晚上十时。借阅图书请使用本人有效证件，每次最多借阅十册，借期三十天。在没有其他读者预约的情况下，可以通过系统办理一次续借。遇到设备故障，请记录发生时间和设备编号，联系当班工作人员。离馆前请带走个人物品，将桌椅放回原位。节假日期间的具体安排将通过网站另行通知。",
    "实验室希望比较两种排序算法在不同输入规模下的表现。研究人员先用固定的随机种子生成多组整数序列，再把同一份数据分别交给两个程序处理。为了减少磁盘读写的影响，计时从数据加载完成后开始，在排序结束时停止。每轮运行结束后，程序检查结果是否有序，同时确认元素没有丢失或重复。对于已经接近有序的输入，有些算法可以显著减少比较次数。在报告中，研究人员分别列出了随机输入和近乎有序输入的结果，并说明测试机器的配置。"
]

if __name__ == "__main__":
    tok = AutoTokenizer.from_pretrained(HF, local_files_only=True)
    cases = json.loads(Path("baseline.json").read_text())
    rows = pq.read_table(WIKI, columns=["text"]).column("text").to_pylist()
    for i, passage in enumerate(ZH, 2):
        cases["zh"+str(i)] = tok.encode(passage, add_special_tokens=False)
        start = 700 + 100*(i-2)
        en = tok.encode("\n\n".join(rows[start:start+100]), add_special_tokens=False)
        assert len(en) >= 256
        cases["wiki"+str(i)] = en[:256]
    assert max(map(len, cases.values())) <= 512
    Path("cases.json").write_text(json.dumps(cases, indent=2)+"\n")
    print({k:len(v) for k,v in cases.items()})
