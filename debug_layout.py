#!/usr/bin/env python3
"""
调试HTML布局问题
"""
from playwright.sync_api import sync_playwright
import time

def debug_html_layout():
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=False)
        page = browser.new_page(viewport={'width': 1280, 'height': 800})
        page.goto('file:///Users/xiaoxiaobo/CS336/assignment1/hh.html')
        
        # 等待页面加载
        time.sleep(3)
        
        # 检查时间线元素
        timeline_info = page.evaluate('''() => {
            const items = document.querySelectorAll('.timeline-item');
            const result = [];
            
            for (let i = 0; i < items.length; i++) {
                const item = items[i];
                const rect = item.getBoundingClientRect();
                const title = item.querySelector('.timeline-title')?.textContent || '';
                const description = item.querySelector('.timeline-description')?.textContent || '';
                const visible = rect.top >= 0 && rect.bottom <= window.innerHeight;
                
                result.push({
                    index: i,
                    title: title,
                    description: description,
                    visible: visible,
                    top: rect.top,
                    bottom: rect.bottom,
                    height: rect.height
                });
            }
            
            return result;
        }''')
        
        print('=== 时间线元素分析 ===')
        print(f'总共有 {len(timeline_info)} 个时间线项目')
        
        for item in timeline_info:
            status = '可见' if item['visible'] else '不可见'
            print(f'\n第{item["index"]+1}项 ({status}):')
            print(f'  标题: {item["title"]}')
            print(f'  描述: {item["description"][:50]}...' if item['description'] else '  描述: 无')
            print(f'  位置: {item["top"]:.0f}px - {item["bottom"]:.0f}px (高度: {item["height"]:.0f}px)')
        
        # 检查内容区域
        content_info = page.evaluate('''() => {
            const container = document.querySelector('.container');
            const mainContent = document.querySelector('.main-content');
            const rightSection = document.querySelector('.right-section');
            const timeline = document.querySelector('.timeline');
            
            const elements = [
                {name: 'container', el: container},
                {name: 'main-content', el: mainContent},
                {name: 'right-section', el: rightSection},
                {name: 'timeline', el: timeline}
            ];
            
            const result = {};
            
            elements.forEach(elem => {
                if (elem.el) {
                    const rect = elem.el.getBoundingClientRect();
                    result[elem.name] = {
                        height: rect.height,
                        scrollHeight: elem.el.scrollHeight,
                        clientHeight: elem.el.clientHeight,
                        overflow: elem.el.scrollHeight > elem.el.clientHeight
                    };
                }
            });
            
            return result;
        }''')
        
        print('\n=== 容器尺寸分析 ===')
        for name, info in content_info.items():
            print(f'{name}:')
            print(f'  实际内容高度: {info["scrollHeight"]}px')
            print(f'  可视区域高度: {info["clientHeight"]}px')
            print(f'  是否溢出: {info["overflow"]}')
            print(f'  渲染高度: {info["height"]}px')
        
        # 截图保存
        page.screenshot(path='debug_layout.png', full_page=True)
        print('\n截图已保存为 debug_layout.png')
        
        browser.close()

if __name__ == "__main__":
    debug_html_layout()