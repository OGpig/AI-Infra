"""Build the self-contained fieldbook. Run from any directory with markdown-it-py."""
from html import escape
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import sys
from urllib.parse import quote, unquote, urlsplit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DOC = ROOT/'docs'/'rk3576-lab'
OUT = DOC.with_suffix('.html')
sys.path.insert(0, str(ROOT/'build'/'fieldbook'/'lib'))
from markdown_it import MarkdownIt

BASE = '16709aa846a32f97fb7e059b32611da8662c841a'
BRANCH = 'codex/rk3576-fieldbook'
GH = 'https://github.com/OGpig/AI-Infra'
md = MarkdownIt('commonmark', {'html': False}).enable('table')


def read(file):
    return file.read_text(encoding='utf8')


def link(url):
    u = urlsplit(url)
    if u.scheme == 'https' or url.startswith('#'):
        return url
    assert not u.scheme and not u.netloc, url
    path = (DOC / unquote(u.path)).resolve()
    rel = path.relative_to(ROOT).as_posix()
    assert path.exists(), url
    if u.fragment.startswith('L') and path.is_file():
        n = len(path.read_bytes().splitlines())
        assert all(1 <= int(i) <= n for i in re.findall(r'L(\d+)', u.fragment)), url
    rev = BRANCH if rel.startswith(('results/fieldbook/', 'tools/fieldbook/', 'docs/rk3576-lab')) else BASE
    return f"{GH}/{'tree' if path.is_dir() else 'blob'}/{rev}/{quote(rel)}" + (
        '#' + u.fragment if u.fragment else '')


def render(source):
    tokens = md.parse(source)
    for t in tokens:
        for c in t.children or []:
            if c.type == 'link_open':
                c.attrSet('href', link(c.attrGet('href')))
                c.attrSet('target', '_blank')
                c.attrSet('rel', 'noopener noreferrer')
            assert c.type != 'image', 'Use inline assets only'
    result = md.renderer.render(tokens, md.options, {})
    return result.replace('<table>', '<div class="scroll"><table>').replace('</table>', '</table></div>')


def chapters():
    for num, file in enumerate(sorted(DOC.glob('[0-9][0-9]-*.md')), 1):
        assert int(file.name[:2]) == num
        body = read(file)
        lines = body.splitlines()
        headings = [t.map[0] for t in md.parse(body)
                    if t.type == 'heading_open' and t.tag == 'h2']
        title = lines[0].removeprefix('# ')
        intro = render('\n'.join(lines[1:headings[0]]))
        questions = [(lines[a][3:], render('\n'.join(lines[a+1:b])))
                     for a,b in zip(headings, headings[1:]+[len(lines)])]
        yield f'{num:02d}', title, intro, questions


def widgets():
    runs = {name:json.loads((ROOT/'results'/'fieldbook'/f'{name}.json').read_bytes())
            for name in ('pass1','pass2','rk8')}
    data = json.dumps(runs, separators=(',',':'), ensure_ascii=False).replace('<',r'\u003c')
    return {'q05-03':read(HERE/'kv-widget.html'),
            'q07-02':read(HERE/'timeline.html').replace('__FIELD_DATA__', data)}


class Check(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.refs = set()

    def handle_starttag(self, tag, attrs):
        props = dict(attrs)
        if 'id' in props:
            assert props['id'] not in self.ids, props['id']
            self.ids.add(props['id'])
        if tag == 'a' and props.get('href','').startswith('#'):
            self.refs.add(props['href'][1:])
        assert 'src' not in props and tag not in ('link','iframe'), tag


def build():
    chapters_data = list(chapters())
    nav, text = [], []
    groups = {'01':'模型与数据', '04':'算子与调度', '07':'Linux 与实验'}
    extra = widgets()
    count = 0
    for num, title, intro, questions in chapters_data:
        if num in groups:
            nav.append(f'<div class="group">{groups[num]}</div>')
        title = escape(title)
        nav.append(f'<details id="d{num}"><summary><b>{num}</b>{title}</summary>'
                   f'<a class="intro" href="#c{num}">本章导读</a>')
        text.append(f'<article id="c{num}"><header><span class="eyebrow">第 {num} 章</span>'
                    f'<h2>{title}</h2>{intro}</header>')
        for i, (q, answer) in enumerate(questions,1):
            count += 1
            label = f'{num}.{i:02d}'
            key = f'q{num}-{i:02d}'
            q = escape(q)
            nav.append(f'<a href="#{key}">{q}</a>')
            text.append(f'<section id="{key}"><a class="qid" href="#{key}">Q {label}</a>'
                        f'<h2>{q}</h2><div class="answer">{answer}</div>'
                        f'{extra.pop(key,"")}</section>')
        nav.append('</details>')
        text.append('</article>')
    assert len(chapters_data) == 10 and not extra
    contents = read(HERE/'page.html')
    for k,v in {'NAV':'\n'.join(nav), 'TEXT':'\n'.join(text), 'COUNT':str(count),
                'CSS':read(HERE/'book.css'), 'SCRIPT':read(HERE/'book.js'),
                'GIT':f'{GH}/tree/{BRANCH}'}.items():
        contents = contents.replace('@@'+k+'@@', v)
    assert '@@' not in contents and '__FIELD_DATA__' not in contents
    contents = '\n'.join(line.rstrip() for line in contents.splitlines())+'\n'
    check = Check()
    check.feed(contents)
    assert check.refs <= check.ids, check.refs - check.ids
    OUT.write_bytes(contents.encode())
    print(f'{OUT.name} / {count} questions / {contents.count("<table>")} tables / '
          f'{contents.count("<pre>")} blocks / {len(contents.encode())} bytes')


if __name__ == '__main__':
    build()
