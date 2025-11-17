# detect_layout_issues.py
# 用法：
#   python detect_layout_issues.py --file your.html --screenshot out.png
#   或：python detect_layout_issues.py --html "<!DOCTYPE html>...>" --screenshot out.png

import argparse, json, pathlib, sys
from playwright.sync_api import sync_playwright

JS_DETECTOR = r"""
() => {
  const container = document.querySelector('.container');
  if (!container) return { error: "Missing .container" };

  const isVisible = (el) => {
    const cs = getComputedStyle(el);
    return cs.display !== 'none' && cs.visibility !== 'hidden' && +cs.opacity !== 0;
  };

  // 仅检查这两个层级，避免把父子关系误判为重叠
  const scopeSelectors = ['.container > *', '.content-wrapper > *'];
  const uniq = (arr) => [...new Set(arr)];
  const elements = uniq(scopeSelectors.flatMap(s => [...document.querySelectorAll(s)])).filter(isVisible);

  const cRect = container.getBoundingClientRect();
  const rectOf = (el) => el.getBoundingClientRect();

  const serializeRect = (r) => ({top:r.top,left:r.left,right:r.right,bottom:r.bottom,width:r.width,height:r.height});

  const overflow = [];
  for (const el of elements) {
    const r = rectOf(el);
    const ov = {
      top: r.top < cRect.top,
      left: r.left < cRect.left,
      right: r.right > cRect.right,
      bottom: r.bottom > cRect.bottom
    };
    if (ov.top || ov.left || ov.right || ov.bottom) {
      overflow.push({
        selector: el.className ? '.' + el.className.split(' ').join('.') : el.tagName.toLowerCase(),
        rect: serializeRect(r),
        container: serializeRect(cRect),
        overflow: ov
      });
    }
  }

  // 兄弟间重叠（同一父元素下）
  const groups = new Map();
  for (const el of elements) {
    const p = el.parentElement;
    if (!groups.has(p)) groups.set(p, []);
    groups.get(p).push(el);
  }
  const overlap = [];
  const intersects = (a, b) => {
    const A = rectOf(a), B = rectOf(b);
    return !(A.right <= B.left || A.left >= B.right || A.bottom <= B.top || A.top >= B.bottom);
  };
  for (const list of groups.values()) {
    for (let i = 0; i < list.length; i++) {
      for (let j = i + 1; j < list.length; j++) {
        const a = list[i], b = list[j];
        if (!isVisible(a) || !isVisible(b)) continue;
        if (intersects(a, b)) {
          overlap.push({
            a: a.className ? '.' + a.className.split(' ').join('.') : a.tagName.toLowerCase(),
            b: b.className ? '.' + b.className.split(' ').join('.') : b.tagName.toLowerCase()
          });
        }
      }
    }
  }

  // 自身内容溢出（scroll > client）
  const selfOverflow = [];
  for (const el of elements) {
    const cs = getComputedStyle(el);
    const hasFixedBox = (!!parseFloat(cs.width) && !!parseFloat(cs.height));
    if (hasFixedBox) {
      const oh = el.scrollHeight > el.clientHeight;
      const ow = el.scrollWidth > el.clientWidth;
      if (oh || ow) {
        selfOverflow.push({
          selector: el.className ? '.' + el.className.split(' ').join('.') : el.tagName.toLowerCase(),
          scrollHeight: el.scrollHeight, clientHeight: el.clientHeight,
          scrollWidth: el.scrollWidth, clientWidth: el.clientWidth
        });
      }
    }
  }

  return { overflow, overlap, selfOverflow };
}
"""

JS_HIGHLIGHT = r"""
(report) => {
  const draw = (el, color) => { el.style.outline = `3px solid ${color}`; el.style.outlineOffset = '-1px'; };
  const find = (sel) => document.querySelector(sel.replace(/\.+/g,'.')); // 朴素查找

  (report.overflow || []).forEach(x => { const el = find(x.selector); if (el) draw(el, 'red'); });
  (report.overlap || []).forEach(pair => {
    const a = find(pair.a), b = find(pair.b);
    if (a) draw(a, 'orange'); if (b) draw(b, 'orange');
  });
  (report.selfOverflow || []).forEach(x => { const el = find(x.selector); if (el) draw(el, 'crimson'); });
}
"""

def calculate_layout_score(report):
    """计算布局质量分数（0-100分），作为强化学习的奖励值"""
    base_score = 100
    
    # 越界问题扣分（每个越界元素扣10分）
    overflow_penalty = len(report.get("overflow", [])) * 10
    
    # 重叠问题扣分（每个重叠对扣15分）
    overlap_penalty = len(report.get("overlap", [])) * 15
    
    # 内容溢出问题扣分（每个溢出元素扣20分）
    self_overflow_penalty = len(report.get("selfOverflow", [])) * 20
    
    # 计算最终分数，确保不低于0分
    final_score = max(0, base_score - overflow_penalty - overlap_penalty - self_overflow_penalty)
    
    return {
        "score": final_score,
        "penalties": {
            "overflow": overflow_penalty,
            "overlap": overlap_penalty,
            "self_overflow": self_overflow_penalty
        },
        "details": {
            "overflow_count": len(report.get("overflow", [])),
            "overlap_count": len(report.get("overlap", [])),
            "self_overflow_count": len(report.get("selfOverflow", []))
        }
    }


def main():
  ap = argparse.ArgumentParser()
  src = ap.add_mutually_exclusive_group(required=True)
  src.add_argument("--file", help="本地 HTML 文件路径")
  src.add_argument("--html", help="直接传入 HTML 字符串")
  ap.add_argument("--screenshot", help="保存高亮截图路径（如 out.png）")
  ap.add_argument("--timeout", type=int, default=5000, help="加载超时时间(ms)")
  ap.add_argument("--score-only", action="store_true", help="仅输出分数（适合强化学习环境）")
  args = ap.parse_args()

  html_content = ""
  base_url = "file:///"
  if args.file:
    p = pathlib.Path(args.file).resolve()
    html_content = p.read_text(encoding="utf-8")
    base_url = p.parent.as_uri() + "/"
  else:
    html_content = args.html

  with sync_playwright() as pw:
    browser = pw.chromium.launch(headless=True)
    page = browser.new_page(viewport={"width":1280, "height":720})
    # 用 data URL 加 base href 让相对路径资源能解析
    page.set_default_timeout(args.timeout)
    page.set_content(
      f'<base href="{base_url}">' + html_content,
      wait_until="load"
    )

    report = page.evaluate(JS_DETECTOR)
    if isinstance(report, dict) and report.get("error"):
      print("[ERROR]", report["error"]); sys.exit(2)

    # 计算布局质量分数
    score_result = calculate_layout_score(report)
    
    if args.score_only:
        # 仅输出分数（适合强化学习环境）
        print(f"{score_result['score']}")
    else:
        # 详细输出模式
        print("\n=== 越界(相对 .container) ===")
        if report["overflow"]:
          for it in report["overflow"]:
            ov = it["overflow"]
            flags = ",".join([k for k,v in ov.items() if v])
            print(f"- {it['selector']}  ->  {flags}")
        else:
          print("无")

        print("\n=== 重叠(同父元素下) ===")
        if report["overlap"]:
          for it in report["overlap"]:
            print(f"- {it['a']}  ×  {it['b']}")
        else:
          print("无")

        print("\n=== 自身内容溢出(scroll>client) ===")
        if report["selfOverflow"]:
          for it in report["selfOverflow"]:
            print(f"- {it['selector']}  (h {it['scrollHeight']}/{it['clientHeight']}, w {it['scrollWidth']}/{it['clientWidth']})")
        else:
          print("无")

        # 输出分数详情
        print("\n=== 布局质量评分 ===")
        print(f"基础分数: 100")
        print(f"越界扣分: -{score_result['penalties']['overflow']} (共{score_result['details']['overflow_count']}个问题)")
        print(f"重叠扣分: -{score_result['penalties']['overlap']} (共{score_result['details']['overlap_count']}个问题)")
        print(f"溢出扣分: -{score_result['penalties']['self_overflow']} (共{score_result['details']['self_overflow_count']}个问题)")
        print(f"最终分数: {score_result['score']}/100")

    # 保存 JSON（包含分数信息）
    full_report = {
        "layout_issues": report,
        "score": score_result
    }
    out_json = pathlib.Path("layout_report.json")
    out_json.write_text(json.dumps(full_report, ensure_ascii=False, indent=2), encoding="utf-8")
    
    if not args.score_only:
        print(f"\n已写出报告：{out_json.resolve()}")

    # 可选：高亮并截图
    if args.screenshot:
      page.evaluate(JS_HIGHLIGHT, report)
      page.screenshot(path=args.screenshot, full_page=False)
      if not args.score_only:
          print(f"已保存截图：{pathlib.Path(args.screenshot).resolve()}")

    browser.close()

if __name__ == "__main__":
  main()