# -*- coding: utf-8 -*-
"""
AI Media Processor Pro - 智能媒体处理工具
支持图片处理（分类/AI命名/去重）+ 视频处理（截帧/信息提取/AI命名/分类/去重）
支持本地 BLIP 模型 & Hugging Face 在线 API（免费，无需本地模型）
现代化深色 GUI 界面
"""

import os
import sys
import threading
import hashlib
import json
import re
from pathlib import Path
from PIL import Image as PILImage
import urllib.request
import urllib.parse

# 设置镜像源 & 本地模型路径（仅当使用本地模型时生效）
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['HF_HOME'] = 'D:/Python39_64/model_cache'
os.environ['TRANSFORMERS_CACHE'] = 'D:/Python39_64/model_cache/transformers'

try:
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox, simpledialog
    from tkinter import *
except ImportError:
    print("[ERROR] tkinter not found.")
    sys.exit(1)


# ========================================================
#  🌐 在线 AI 模型（Hugging Face Inference API）
# ========================================================

class OnlineAIModel:
    """通过 Hugging Face Inference API 调用 BLIP 模型（免费，无需本地安装）"""

    HF_API_URL = "https://api-inference.huggingface.co/models/Salesforce/blip-image-captioning-base"

    def __init__(self, token="", callback=None):
        self.token = token.strip()
        self.callback = callback

    def log(self, msg):
        if self.callback:
            self.callback(msg)
        print(msg)

    def describe_image(self, image_path):
        """调用在线 API 生成图片描述"""
        try:
            with open(image_path, "rb") as f:
                img_bytes = f.read()

            headers = {"Content-Type": "application/octet-stream"}
            if self.token:
                headers["Authorization"] = f"Bearer {self.token}"

            req = urllib.request.Request(
                self.HF_API_URL,
                data=img_bytes,
                headers=headers,
                method="POST"
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                result = json.loads(resp.read().decode("utf-8"))
                if isinstance(result, list) and result:
                    return result[0].get("generated_text", "")
                elif isinstance(result, dict) and "generated_text" in result:
                    return result["generated_text"]
        except Exception as e:
            self.log(f"[WARN] 在线API调用失败: {e}")
        return None

    def test_connection(self):
        """测试 API 连通性"""
        try:
            headers = {}
            if self.token:
                headers["Authorization"] = f"Bearer {self.token}"
            req = urllib.request.Request(
                "https://huggingface.co",
                headers=headers,
                method="HEAD"
            )
            urllib.request.urlopen(req, timeout=10)
            return True
        except:
            return False


# ========================================================
#  🖼️ 图片处理器
# ========================================================

class ImageProcessor:
    """图片处理器（分类/AI命名/去重）"""

    SUPPORTED_FORMATS = {'.png', '.jpg', '.jpeg', '.gif', '.bmp', '.webp', '.tiff', '.ico'}

    def __init__(self, callback=None, ai_mode="local", hf_token=""):
        self.callback = callback
        self.ai_mode = ai_mode      # "local" or "online"
        self.hf_token = hf_token
        # 本地模型
        self.ai_model = None
        self.ai_processor = None
        # 在线模型
        self.online_model = None

    def log(self, msg):
        if self.callback:
            self.callback(msg)
        print(msg)

    # ---- 本地模型 ----
    def load_local_model(self):
        """加载本地 BLIP 模型"""
        try:
            from transformers import BlipProcessor, BlipForConditionalGeneration
        except ImportError:
            self.log("[ERROR] 未安装 transformers 库")
            return False

        self.log("[INFO] 正在加载本地 BLIP 模型...")
        cache_dir = 'D:/Python39_64/model_cache/transformers'
        model_id = 'Salesforce/blip-image-captioning-base'
        try:
            self.ai_processor = BlipProcessor.from_pretrained(model_id, cache_dir=cache_dir, local_files_only=True)
            self.ai_model = BlipForConditionalGeneration.from_pretrained(model_id, cache_dir=cache_dir, local_files_only=True)
            self.log("[OK] 本地 BLIP 模型加载成功！")
            return True
        except Exception as e:
            self.log(f"[WARN] 本地模型加载失败: {e}")
            self.log("[INFO] 尝试从镜像下载...")
            try:
                self.ai_processor = BlipProcessor.from_pretrained(model_id, cache_dir=cache_dir)
                self.ai_model = BlipForConditionalGeneration.from_pretrained(model_id, cache_dir=cache_dir)
                self.log("[OK] 模型下载并加载成功！")
                return True
            except Exception as e2:
                self.log(f"[ERROR] 模型加载失败: {e2}")
                return False

    # ---- 在线模型 ----
    def init_online_model(self):
        """初始化在线 API 模型"""
        self.online_model = OnlineAIModel(token=self.hf_token, callback=self.callback)
        self.log("[INFO] 在线 AI 模型（HuggingFace API）已就绪")
        return True

    # ---- 通用图片描述 ----
    def get_raw_description(self, image_path):
        """生成图片英文描述"""
        if self.ai_mode == "online":
            if not self.online_model:
                self.init_online_model()
            result = self.online_model.describe_image(str(image_path))
            if result:
                return self._clean_caption(result)
            return None
        else:
            # 本地模型
            if not self.ai_model or not self.ai_processor:
                return None
            try:
                import torch
                img = PILImage.open(image_path).convert('RGB')
                inputs = self.ai_processor(img, return_tensors="pt")
                out = self.ai_model.generate(**inputs, max_length=50)
                caption = self.ai_processor.decode(out[0], skip_special_tokens=True)
                return self._clean_caption(caption)
            except Exception as e:
                self.log(f"[ERROR] 本地AI描述失败: {e}")
                return None

    def _clean_caption(self, caption):
        """清理描述文字"""
        clean = re.sub(r'[^\w\s]', ' ', caption)
        clean = re.sub(r'\s+', ' ', clean).strip()
        skip_words = {'a', 'an', 'the', 'is', 'are', 'was', 'were', 'of', 'with',
                      'and', 'in', 'on', 'to', 'for', 'this', 'that', 'these', 'those',
                      'photo', 'image', 'picture'}
        words = [w for w in clean.split() if w.lower() not in skip_words]
        return ' '.join(words[:6]) if words else caption.strip()[:40]

    # ---- 翻译 ----
    def translate_to_chinese(self, text, retries=2):
        """翻译英文到中文 - 多API备选"""
        import time
        if not text:
            return text
        text_clean = re.sub(r'[<>:"/\\|?*]', '', text)

        def try_mymemory():
            emails = ["user1@work.com", "demo@example.com", "translate@example.com",
                      "free@example.com", "help@translate.net"]
            for email in emails:
                try:
                    url = f"https://api.mymemory.translated.net/get?q={urllib.parse.quote(text_clean)}&langpair=en%7Czh-CN&de={email}"
                    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
                    with urllib.request.urlopen(req, timeout=15) as resp:
                        data = json.loads(resp.read().decode('utf-8'))
                        if data.get('responseStatus') == 200:
                            r = data['responseData']['translatedText']
                            if any('\u4e00' <= c <= '\u9fff' for c in r):
                                return r.strip()
                except:
                    continue
            return None

        def try_google():
            try:
                url = f"https://translate.googleapis.com/translate_a/single?client=gtx&sl=en&tl=zh-CN&dt=t&q={urllib.parse.quote(text_clean)}"
                req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
                with urllib.request.urlopen(req, timeout=15) as resp:
                    data = json.loads(resp.read().decode('utf-8'))
                    if data and data[0]:
                        r = ''.join(item[0] for item in data[0] if item[0])
                        if any('\u4e00' <= c <= '\u9fff' for c in r):
                            return r.strip()
            except:
                pass
            return None

        for _ in range(2):
            for api in [try_mymemory, try_google]:
                try:
                    r = api()
                    if r:
                        return r
                except:
                    continue
            time.sleep(1)
        return text_clean

    # ---- 图片处理主流程 ----
    def get_image_hash(self, filepath):
        try:
            with open(filepath, 'rb') as f:
                return hashlib.md5(f.read()).hexdigest()
        except:
            return None

    # 分类关键词
    CATEGORY_KEYWORDS = {
        'anime': ['anime', 'manga', 'cartoon', 'chibi', 'waifu', 'celestial'],
        'portrait': ['portrait', 'avatar', 'icon', 'headshot', 'profile', 'face'],
        'illustration': ['illustration', 'artwork', 'drawing', 'painting', 'sketch', 'art', 'graphic', 'vector'],
        'realistic': ['realistic', 'photograph', 'photo', 'actual', 'photorealistic'],
        '3d': ['3d', 'cg', 'render', 'blender', 'three dimensional'],
        'landscape': ['landscape', 'scene', 'sky', 'mountain', 'building', 'city', 'nature',
                      'ocean', 'beach', 'forest', 'garden', 'sunset', 'sunrise', 'night'],
        'animal': ['cat', 'dog', 'bird', 'animal', 'rabbit', 'bear', 'fox', 'wolf',
                   'fish', 'butterfly', 'dragon', 'panda', 'kitten', 'puppy'],
        'other': [],
    }
    CATEGORY_ZH = {
        'anime': '动漫', 'portrait': '头像', 'illustration': '插画',
        'realistic': '写实', '3d': '3D', 'landscape': '风景', 'animal': '动物', 'other': '其他',
    }
    PRIORITY = ['animal', 'anime', 'portrait', 'illustration', 'realistic', '3d', 'landscape', 'other']

    def detect_category(self, desc):
        desc_lower = desc.lower()
        for cat in self.PRIORITY:
            if cat == 'other':
                continue
            if any(kw in desc_lower for kw in self.CATEGORY_KEYWORDS.get(cat, [])):
                return cat
        return 'other'

    def process(self, source_dir, options, progress_callback=None, cancel_check=None):
        """处理图片主流程"""
        def report(current, total, step, file=""):
            if cancel_check and cancel_check():
                raise KeyboardInterrupt("Cancelled")
            if progress_callback:
                progress_callback(current, total, step, file)

        source_path = Path(source_dir)
        if not source_path.exists():
            self.log(f"[ERROR] 文件夹不存在: {source_dir}")
            return False

        images = []
        for ext in self.SUPPORTED_FORMATS:
            images.extend(source_path.rglob(f"*{ext}"))
            images.extend(source_path.rglob(f"*{ext.upper()}"))
        images = list(set(images))

        if not images:
            self.log("[ERROR] 未找到任何图片！")
            return False

        total = len(images)
        self.log(f"[INFO] 找到 {total} 张图片")

        ai_results = {}
        need_ai = options.get('rename', False) or options.get('classify', False)
        translate_cache = {}

        def cached_translate(text):
            if not text:
                return "图片"
            if text in translate_cache:
                return translate_cache[text]
            r = self.translate_to_chinese(text)
            translate_cache[text] = r
            return r

        if need_ai:
            # 加载 AI
            if self.ai_mode == "local":
                if not self.ai_model:
                    if not self.load_local_model():
                        self.log("[ERROR] AI 模型加载失败！")
                        return False
            else:
                self.init_online_model()

            from concurrent.futures import ThreadPoolExecutor, as_completed
            max_workers = min(4, os.cpu_count() or 2)
            self.log(f"[INFO] 使用 {max_workers} 线程并行分析...")

            def process_one(img):
                raw_desc = self.get_raw_description(img) or "image"
                cat_en = self.detect_category(raw_desc)
                cat_zh = self.CATEGORY_ZH.get(cat_en, '其他')
                chinese_desc = cached_translate(raw_desc)
                return img, {'desc_en': raw_desc, 'category_en': cat_en,
                             'category_zh': cat_zh, 'desc_for_file': chinese_desc}

            completed = 0
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_to_img = {executor.submit(process_one, img): img for img in images}
                for future in as_completed(future_to_img):
                    if cancel_check and cancel_check():
                        return False
                    completed += 1
                    report(completed, total, "[1/3] AI分析...", future_to_img[future].name)
                    try:
                        img, result = future.result()
                        ai_results[img] = result
                    except Exception as e:
                        img = future_to_img[future]
                        ai_results[img] = {'desc_en': '', 'category_en': 'other',
                                           'category_zh': '其他', 'desc_for_file': 'image'}

            self.log(f"[OK] AI 分析完成：{len(ai_results)} 张")

        # 步骤2：重命名 + 分类
        results = {'total': total, 'duplicates': 0, 'classified': 0, 'renamed': 0}
        if options.get('rename', False) or options.get('classify', False):
            cat_counters = {}
            for i, img in enumerate(images):
                if cancel_check and cancel_check():
                    return False
                report(i + 1, total, "[2/3] 重命名...", img.name)
                try:
                    ai_info = ai_results.get(img, {'desc_for_file': 'image', 'category_en': 'other', 'category_zh': '其他'})
                    desc_for_file = ai_info.get('desc_for_file', 'image')
                    cat_zh = ai_info['category_zh']
                    cat_counters.setdefault(cat_zh, 0)
                    cat_counters[cat_zh] += 1
                    idx = cat_counters[cat_zh]
                    new_name = re.sub(r'[<>:"/\\|?*]', '', f"{desc_for_file}_{idx:03d}{img.suffix.lower()}")
                    cat_dir = source_path / cat_zh
                    cat_dir.mkdir(exist_ok=True)
                    base, ext = new_name.rsplit('.', 1) if '.' in new_name else (new_name, img.suffix.lstrip('.'))
                    counter = 1
                    new_path = cat_dir / new_name
                    while new_path.exists() and new_path != img:
                        new_path = cat_dir / f"{base}_{counter}.{ext}"
                        counter += 1
                    if new_path != img:
                        img.rename(new_path)
                        results['renamed'] += 1
                    self.log(f"  → [{cat_zh}] {new_path.name}")
                except Exception as e:
                    self.log(f"  [ERROR] {img.name}: {e}")
            results['classified'] = len(images)

        # 步骤3：去重
        if options.get('deduplicate', False):
            all_imgs = [f for f in source_path.rglob("*")
                        if f.is_file() and f.suffix.lower() in self.SUPPORTED_FORMATS]
            hashes = {}
            duplicates = []
            for i, img in enumerate(all_imgs):
                if cancel_check and cancel_check():
                    return False
                report(i + 1, len(all_imgs), "[3/3] 去重...", img.name)
                h = self.get_image_hash(img)
                if h:
                    if h in hashes:
                        duplicates.append(img)
                    else:
                        hashes[h] = img
            dup_dir = source_path / "Duplicates"
            dup_dir.mkdir(exist_ok=True)
            for dup in duplicates:
                dest = dup_dir / dup.name
                if not dest.exists():
                    dup.rename(dest)
                    results['duplicates'] += 1
            self.log(f"[OK] 去重完成：{len(duplicates)} 张重复")

        self.log("=" * 40)
        self.log(f"  📊 总计: {results['total']} 张 | 重命名: {results['renamed']} | 去重: {results['duplicates']}")
        self.log("=" * 40)
        return True


# ========================================================
#  🎬 视频处理器
# ========================================================

class VideoProcessor:
    """视频处理器（截帧/信息提取/AI命名/分类/去重）"""

    SUPPORTED_FORMATS = {'.mp4', '.avi', '.mkv', '.mov', '.wmv', '.flv', '.m4v',
                         '.webm', '.3gp', '.ts', '.rmvb', '.rm'}

    # 视频内容分类关键词
    VIDEO_CATEGORY_KEYWORDS = {
        '动画': ['anime', 'cartoon', 'animated', 'animation', 'manga', 'chibi'],
        '人物': ['person', 'people', 'man', 'woman', 'girl', 'boy', 'face', 'portrait',
                 'human', 'crowd', 'group'],
        '风景': ['landscape', 'nature', 'sky', 'mountain', 'ocean', 'beach', 'forest',
                 'city', 'building', 'sunset', 'sunrise', 'night', 'scenery'],
        '动物': ['cat', 'dog', 'bird', 'animal', 'rabbit', 'bear', 'fox', 'wolf',
                 'fish', 'panda', 'horse', 'cow'],
        '游戏': ['game', 'gaming', 'gameplay', 'screen', 'computer', 'display', 'monitor'],
        '美食': ['food', 'dish', 'meal', 'restaurant', 'cooking', 'kitchen', 'eat'],
        '运动': ['sport', 'exercise', 'run', 'jump', 'swim', 'fitness', 'gym', 'ball'],
        '其他': [],
    }

    def __init__(self, callback=None, ai_mode="local", hf_token=""):
        self.callback = callback
        self.ai_mode = ai_mode
        self.hf_token = hf_token
        self.image_proc = ImageProcessor(callback=callback, ai_mode=ai_mode, hf_token=hf_token)

    def log(self, msg):
        if self.callback:
            self.callback(msg)
        print(msg)

    def get_video_info(self, video_path):
        """获取视频基本信息（时长/分辨率/帧率）"""
        try:
            from moviepy import VideoFileClip
            clip = VideoFileClip(str(video_path))
            info = {
                'duration': clip.duration,
                'fps': clip.fps,
                'width': clip.w,
                'height': clip.h,
                'size': os.path.getsize(video_path),
            }
            clip.close()
            return info
        except Exception as e:
            self.log(f"[WARN] 获取视频信息失败({video_path.name}): {e}")
            return None

    def extract_frame(self, video_path, output_path, time_sec=1.0):
        """提取视频某时刻的帧并保存为图片"""
        try:
            from moviepy import VideoFileClip
            clip = VideoFileClip(str(video_path))
            # 确保时间不超过视频时长
            t = min(time_sec, clip.duration * 0.1)  # 取10%处，避免片头黑屏
            t = max(t, 0.5)
            frame = clip.get_frame(t)
            clip.close()
            img = PILImage.fromarray(frame)
            img.save(str(output_path))
            return True
        except Exception as e:
            self.log(f"[WARN] 截帧失败({video_path.name}): {e}")
            return False

    def get_video_hash(self, filepath, chunk_size=8192):
        """计算视频文件的 MD5（只读取前/中/后各 chunk，加速大文件）"""
        try:
            size = os.path.getsize(filepath)
            md5 = hashlib.md5()
            with open(filepath, 'rb') as f:
                # 读取开头
                md5.update(f.read(chunk_size))
                # 读取中间
                if size > chunk_size * 3:
                    f.seek(size // 2)
                    md5.update(f.read(chunk_size))
                # 读取末尾
                if size > chunk_size * 2:
                    f.seek(-chunk_size, 2)
                    md5.update(f.read(chunk_size))
            return md5.hexdigest()
        except:
            return None

    def detect_category(self, desc):
        """根据描述关键词判断视频分类"""
        desc_lower = desc.lower()
        for cat, keywords in self.VIDEO_CATEGORY_KEYWORDS.items():
            if cat == '其他':
                continue
            if any(kw in desc_lower for kw in keywords):
                return cat
        return '其他'

    def format_duration(self, seconds):
        """格式化时长为 mm:ss 或 hh:mm:ss"""
        seconds = int(seconds)
        h = seconds // 3600
        m = (seconds % 3600) // 60
        s = seconds % 60
        if h > 0:
            return f"{h:02d}:{m:02d}:{s:02d}"
        return f"{m:02d}:{s:02d}"

    def format_size(self, bytes_size):
        """格式化文件大小"""
        for unit in ['B', 'KB', 'MB', 'GB']:
            if bytes_size < 1024:
                return f"{bytes_size:.1f}{unit}"
            bytes_size /= 1024
        return f"{bytes_size:.1f}TB"

    def process(self, source_dir, options, progress_callback=None, cancel_check=None):
        """处理视频主流程"""
        def report(current, total, step, file=""):
            if cancel_check and cancel_check():
                raise KeyboardInterrupt("Cancelled")
            if progress_callback:
                progress_callback(current, total, step, file)

        source_path = Path(source_dir)
        if not source_path.exists():
            self.log(f"[ERROR] 文件夹不存在: {source_dir}")
            return False

        # 收集视频文件
        videos = []
        for ext in self.SUPPORTED_FORMATS:
            videos.extend(source_path.rglob(f"*{ext}"))
            videos.extend(source_path.rglob(f"*{ext.upper()}"))
        videos = list(set(videos))

        if not videos:
            self.log("[ERROR] 未找到任何视频文件！")
            return False

        total = len(videos)
        self.log(f"[INFO] 找到 {total} 个视频文件")
        self.log("")

        results = {'total': total, 'renamed': 0, 'classified': 0, 'duplicates': 0}

        # ---- 临时帧目录 ----
        temp_dir = source_path / ".frames_temp"
        temp_dir.mkdir(exist_ok=True)
        translate_cache = {}

        def cached_translate(text):
            if not text:
                return "视频"
            if text in translate_cache:
                return translate_cache[text]
            r = self.image_proc.translate_to_chinese(text)
            translate_cache[text] = r
            return r

        # ---- 初始化 AI ----
        need_ai = options.get('rename', False) or options.get('classify', False)
        if need_ai:
            if self.ai_mode == "local":
                if not self.image_proc.ai_model:
                    self.log("[INFO] 正在加载本地 AI 模型...")
                    if not self.image_proc.load_local_model():
                        self.log("[WARN] AI 模型加载失败，将使用视频元数据命名")
                        need_ai = False
            else:
                self.image_proc.init_online_model()

        # ---- 步骤1: 分析视频 ----
        video_info_map = {}  # path -> {info, frame_path, ai_desc, category, new_name}

        for i, video in enumerate(videos):
            if cancel_check and cancel_check():
                return False
            report(i + 1, total, "[1/3] 分析视频...", video.name)

            entry = {'info': None, 'frame_path': None, 'ai_desc': '', 'category': '其他', 'chinese_name': ''}

            # 获取视频信息
            info = self.get_video_info(video)
            entry['info'] = info

            if info:
                dur_str = self.format_duration(info['duration'])
                size_str = self.format_size(info['size'])
                self.log(f"  📹 {video.name} | {info['width']}x{info['height']} | {dur_str} | {size_str}")

            # 截取帧
            if need_ai or True:  # 总是尝试截帧
                frame_path = temp_dir / f"frame_{video.stem}.jpg"
                success = self.extract_frame(video, frame_path)
                if success:
                    entry['frame_path'] = frame_path

            # AI 描述帧
            if need_ai and entry['frame_path'] and entry['frame_path'].exists():
                raw_desc = self.image_proc.get_raw_description(entry['frame_path']) or ""
                entry['ai_desc'] = raw_desc
                entry['category'] = self.detect_category(raw_desc)
                if raw_desc:
                    entry['chinese_name'] = cached_translate(raw_desc)
                else:
                    entry['chinese_name'] = '视频'
            elif info:
                # 无AI时：用时长+分辨率作为描述
                entry['chinese_name'] = f"{info['width']}x{info['height']}"
                entry['category'] = '其他'

            video_info_map[video] = entry

        self.log(f"\n[OK] 视频分析完成：{len(video_info_map)} 个")
        self.log("")

        # ---- 步骤2: 重命名 + 分类 ----
        if options.get('rename', False) or options.get('classify', False):
            cat_counters = {}
            for i, video in enumerate(videos):
                if cancel_check and cancel_check():
                    return False
                report(i + 1, total, "[2/3] 重命名...", video.name)
                try:
                    entry = video_info_map.get(video, {})
                    cat = entry.get('category', '其他')
                    chinese_name = entry.get('chinese_name', '视频')
                    cat_counters.setdefault(cat, 0)
                    cat_counters[cat] += 1
                    idx = cat_counters[cat]

                    # 构建新文件名
                    new_name = re.sub(r'[<>:"/\\|?*\r\n]', '', f"{chinese_name}_{idx:03d}{video.suffix.lower()}")
                    cat_dir = source_path / cat
                    cat_dir.mkdir(exist_ok=True)

                    # 防重名
                    base = new_name.rsplit('.', 1)[0]
                    ext = video.suffix.lower()
                    new_path = cat_dir / new_name
                    counter = 1
                    while new_path.exists() and new_path != video:
                        new_path = cat_dir / f"{base}_{counter}{ext}"
                        counter += 1

                    if new_path != video:
                        video.rename(new_path)
                        results['renamed'] += 1
                    self.log(f"  → [{cat}] {new_path.name}")
                except Exception as e:
                    self.log(f"  [ERROR] {video.name}: {e}")
            results['classified'] = len(videos)

        # ---- 步骤3: 去重 ----
        if options.get('deduplicate', False):
            all_videos = [f for f in source_path.rglob("*")
                          if f.is_file() and f.suffix.lower() in self.SUPPORTED_FORMATS]
            hashes = {}
            duplicates = []
            for i, v in enumerate(all_videos):
                if cancel_check and cancel_check():
                    return False
                report(i + 1, len(all_videos), "[3/3] 去重...", v.name)
                h = self.get_video_hash(v)
                if h:
                    if h in hashes:
                        duplicates.append(v)
                    else:
                        hashes[h] = v
            dup_dir = source_path / "重复视频"
            dup_dir.mkdir(exist_ok=True)
            for dup in duplicates:
                dest = dup_dir / dup.name
                if not dest.exists():
                    dup.rename(dest)
                    results['duplicates'] += 1
            self.log(f"[OK] 去重完成：{len(duplicates)} 个重复视频")

        # ---- 清理临时帧文件 ----
        try:
            import shutil
            shutil.rmtree(str(temp_dir), ignore_errors=True)
        except:
            pass

        self.log("")
        self.log("=" * 40)
        self.log(f"  📊 总计: {results['total']} 个 | 重命名: {results['renamed']} | 去重: {results['duplicates']}")
        self.log("=" * 40)
        return True


# ========================================================
#  🖥️ GUI 界面
# ========================================================

class ModernGUI:
    """现代化 GUI 界面 - 图片 + 视频双模块"""

    COLORS = {
        'bg': '#1a1a2e',
        'bg_light': '#16213e',
        'bg_card': '#1f2b47',
        'primary': '#e94560',
        'secondary': '#0f3460',
        'accent': '#533483',
        'text': '#ffffff',
        'text_secondary': '#8892b0',
        'success': '#4ecca3',
        'warning': '#f5a623',
        'border': '#2a3a5a',
        'video_active': '#e67e22',   # 视频模块橙色
        'online_active': '#3498db',  # 在线API蓝色
    }

    def __init__(self):
        self.root = tk.Tk()
        self.root.title("AI Media Processor Pro - 智能媒体处理工具")
        self.root.geometry("660x700")
        self.root.configure(bg=self.COLORS['bg'])
        self.root.resizable(False, False)

        # 居中
        self.root.update_idletasks()
        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight()
        x = (sw - 660) // 2
        y = (sh - 700) // 2
        self.root.geometry(f"660x700+{x}+{y}")

        self.folder_path = StringVar()
        self.cancel_requested = False
        self.was_cancelled = False
        self.current_mode = "image"   # "image" or "video"
        self.ai_mode = "local"        # "local" or "online"
        self.hf_token = ""

        self.image_processor = ImageProcessor(callback=self.log, ai_mode=self.ai_mode)
        self.video_processor = VideoProcessor(callback=self.log, ai_mode=self.ai_mode)

        self.setup_ui()

        # 后台检查本地 AI 模型
        threading.Thread(target=self.check_ai_model, daemon=True).start()

    # ---- 模型检查 ----
    def check_ai_model(self):
        try:
            model_cache = Path("D:/Python39_64/model_cache/transformers")
            model_dirs = list(model_cache.glob("models--Salesforce--blip*")) if model_cache.exists() else []
            model_ready = False
            model_size = 0
            if model_dirs:
                snapshots_dir = model_dirs[0] / "snapshots"
                if snapshots_dir.exists():
                    for snap_dir in snapshots_dir.iterdir():
                        if snap_dir.is_dir():
                            big_files = [f for f in snap_dir.iterdir()
                                         if f.is_file() and f.stat().st_size > 500 * 1024 * 1024]
                            if big_files:
                                model_ready = True
                                model_size = big_files[0].stat().st_size / (1024 ** 3)
                                break
            if self.ai_mode == "online":
                self.root.after(0, lambda: self._set_status("🌐 在线AI已启用（无需本地模型）", self.COLORS['online_active']))
            elif model_ready:
                size_str = f"{model_size:.1f}GB" if model_size > 1 else f"{model_size * 1024:.0f}MB"
                self.root.after(0, lambda: self._set_status(f"✅ 本地AI模型已就绪 ({size_str})", self.COLORS['success']))
            else:
                self.root.after(0, lambda: self._set_status("⚠️ 本地AI模型未安装（可切换在线模式）", self.COLORS['warning']))
        except Exception as e:
            self.root.after(0, lambda: self._set_status("⚠️ 模型检查失败", self.COLORS['warning']))

    def _set_status(self, text, color):
        self.status_label.config(text=text, fg=color)

    def cancel_processing(self):
        self.cancel_requested = True
        self.was_cancelled = True
        self._set_status("⚠️ 已发送取消请求...", self.COLORS['warning'])

    # ---- 设置 UI ----
    def setup_ui(self):
        main_frame = Frame(self.root, bg=self.COLORS['bg'])
        main_frame.pack(fill=BOTH, expand=True, padx=30, pady=20)

        # ============ 顶部标题 ============
        header_frame = Frame(main_frame, bg=self.COLORS['bg'])
        header_frame.pack(fill=X, pady=(0, 15))
        Label(header_frame, text="🎬 AI 媒体处理器 Pro",
              font=("Microsoft YaHei", 20, "bold"),
              bg=self.COLORS['bg'], fg=self.COLORS['text']).pack(side=LEFT)
        Label(header_frame, text="图片 · 视频 · AI智能",
              font=("Microsoft YaHei", 9),
              bg=self.COLORS['bg'], fg=self.COLORS['text_secondary']).pack(side=RIGHT, pady=(8, 0))

        # ============ 模块切换卡片 ============
        module_frame = Frame(main_frame, bg=self.COLORS['bg'])
        module_frame.pack(fill=X, pady=(0, 12))

        # 图片处理卡片
        self.img_card = Frame(module_frame, bg=self.COLORS['primary'], padx=15, pady=10,
                              relief=FLAT, bd=0, cursor="hand2")
        self.img_card.pack(side=LEFT, fill=BOTH, expand=True, padx=(0, 6))
        self.img_card.bind("<Button-1>", lambda e: self.switch_mode("image"))
        Label(self.img_card, text="🖼️ 图片处理", font=("Microsoft YaHei", 11, "bold"),
              bg=self.COLORS['primary'], fg=self.COLORS['text'],
              cursor="hand2").pack(anchor=W)
        self.img_card_sub = Label(self.img_card, text="● 当前激活",
                                   font=("Microsoft YaHei", 9),
                                   bg=self.COLORS['primary'], fg=self.COLORS['text'],
                                   cursor="hand2")
        self.img_card_sub.pack(anchor=W)
        for w in [self.img_card, self.img_card_sub]:
            w.bind("<Button-1>", lambda e: self.switch_mode("image"))

        # 视频处理卡片
        self.vid_card = Frame(module_frame, bg=self.COLORS['bg_card'], padx=15, pady=10,
                              relief=FLAT, bd=0, cursor="hand2")
        self.vid_card.pack(side=LEFT, fill=BOTH, expand=True, padx=(6, 0))
        Label(self.vid_card, text="🎬 视频处理", font=("Microsoft YaHei", 11, "bold"),
              bg=self.COLORS['bg_card'], fg=self.COLORS['text_secondary'],
              cursor="hand2").pack(anchor=W)
        self.vid_card_sub = Label(self.vid_card, text="点击切换",
                                   font=("Microsoft YaHei", 9),
                                   bg=self.COLORS['bg_card'], fg=self.COLORS['text_secondary'],
                                   cursor="hand2")
        self.vid_card_sub.pack(anchor=W)
        for w in [self.vid_card, self.vid_card_sub]:
            w.bind("<Button-1>", lambda e: self.switch_mode("video"))

        # ============ AI 模式选择 ============
        ai_frame = Frame(main_frame, bg=self.COLORS['bg_card'], padx=15, pady=10)
        ai_frame.pack(fill=X, pady=(0, 12))
        Label(ai_frame, text="🤖 AI 模式", font=("Microsoft YaHei", 10, "bold"),
              bg=self.COLORS['bg_card'], fg=self.COLORS['text']).pack(side=LEFT, padx=(0, 15))

        self.ai_mode_var = StringVar(value="local")
        for val, label in [("local", "🖥️ 本地模型（离线）"), ("online", "🌐 在线API（免费·无需安装）")]:
            rb = Radiobutton(ai_frame, text=label, variable=self.ai_mode_var, value=val,
                             font=("Microsoft YaHei", 9),
                             bg=self.COLORS['bg_card'], fg=self.COLORS['text'],
                             activebackground=self.COLORS['bg_card'],
                             activeforeground=self.COLORS['primary'],
                             selectcolor=self.COLORS['secondary'],
                             cursor="hand2",
                             command=self.on_ai_mode_change)
            rb.pack(side=LEFT, padx=(0, 15))

        # Token 输入（在线模式时显示）
        self.token_frame = Frame(ai_frame, bg=self.COLORS['bg_card'])
        self.token_entry = Entry(self.token_frame, width=20,
                                  font=("Consolas", 9),
                                  bg=self.COLORS['bg'], fg=self.COLORS['text'],
                                  insertbackground=self.COLORS['text'],
                                  relief=FLAT, show="*")
        self.token_entry.pack(side=LEFT, ipady=4, padx=(0, 5))
        Label(self.token_frame, text="HF Token(选填)",
              font=("Microsoft YaHei", 8),
              bg=self.COLORS['bg_card'], fg=self.COLORS['text_secondary']).pack(side=LEFT)

        # ============ 文件夹选择 ============
        folder_card = Frame(main_frame, bg=self.COLORS['bg_card'], padx=15, pady=12)
        folder_card.pack(fill=X, pady=(0, 12))
        self.folder_label = Label(folder_card, text="📁 选择图片文件夹",
                                   font=("Microsoft YaHei", 10, "bold"),
                                   bg=self.COLORS['bg_card'], fg=self.COLORS['text'])
        self.folder_label.pack(anchor=W, pady=(0, 8))
        path_row = Frame(folder_card, bg=self.COLORS['bg_card'])
        path_row.pack(fill=X)
        Entry(path_row, textvariable=self.folder_path,
              font=("Microsoft YaHei", 10),
              bg=self.COLORS['bg'], fg=self.COLORS['text'],
              insertbackground=self.COLORS['text'],
              relief=FLAT).pack(side=LEFT, fill=X, expand=True, ipady=6)
        Button(path_row, text="浏览", font=("Microsoft YaHei", 10),
               bg=self.COLORS['secondary'], fg=self.COLORS['text'],
               activebackground=self.COLORS['primary'], activeforeground=self.COLORS['text'],
               relief=FLAT, padx=12, pady=4, cursor="hand2",
               command=self.browse_folder).pack(side=RIGHT, padx=(8, 0))

        # ============ 功能选项 ============
        options_card = Frame(main_frame, bg=self.COLORS['bg_card'], padx=15, pady=12)
        options_card.pack(fill=X, pady=(0, 12))
        Label(options_card, text="⚙️ 选择功能",
              font=("Microsoft YaHei", 10, "bold"),
              bg=self.COLORS['bg_card'], fg=self.COLORS['text']).pack(anchor=W, pady=(0, 10))

        self.deduplicate_var = BooleanVar(value=True)
        self.classify_var = BooleanVar(value=True)
        self.rename_var = BooleanVar(value=True)

        options_row = Frame(options_card, bg=self.COLORS['bg_card'])
        options_row.pack(fill=X)
        for text, var in [("🔄 去重", self.deduplicate_var),
                          ("📂 分类", self.classify_var),
                          ("✨ AI命名", self.rename_var)]:
            Checkbutton(options_row, text=text, font=("Microsoft YaHei", 10),
                        bg=self.COLORS['bg_card'], fg=self.COLORS['text'],
                        activebackground=self.COLORS['bg_card'],
                        activeforeground=self.COLORS['primary'],
                        selectcolor=self.COLORS['secondary'],
                        variable=var, cursor="hand2",
                        command=self.on_option_toggle).pack(side=LEFT, padx=(0, 20))

        self.status_label = Label(options_card, text="📡 检查AI模型...",
                                   font=("Microsoft YaHei", 9),
                                   bg=self.COLORS['bg_card'],
                                   fg=self.COLORS['text_secondary'])
        self.status_label.pack(anchor=W, pady=(8, 0))

        # ============ 进度条 ============
        self.progress_frame = Frame(main_frame, bg=self.COLORS['bg'])
        self.progress_var = IntVar(value=0)
        ttk.Progressbar(self.progress_frame, variable=self.progress_var,
                         maximum=100, mode='determinate',
                         style='Horizontal.TProgressbar').pack(fill=X, ipady=8)
        self.progress_label = Label(self.progress_frame, text="",
                                     font=("Microsoft YaHei", 9),
                                     bg=self.COLORS['bg'], fg=self.COLORS['text_secondary'])
        self.progress_label.pack()

        # ============ 按钮区域 ============
        btn_frame = Frame(main_frame, bg=self.COLORS['bg'])
        btn_frame.pack(pady=(12, 0))
        self.start_btn = Button(btn_frame, text="🚀 开始处理",
                                 font=("Microsoft YaHei", 13, "bold"),
                                 bg=self.COLORS['primary'], fg=self.COLORS['text'],
                                 activebackground=self.COLORS['accent'],
                                 activeforeground=self.COLORS['text'],
                                 relief=FLAT, padx=40, pady=10, cursor="hand2",
                                 command=self.start_processing)
        self.start_btn.pack(side=LEFT)
        self.cancel_btn = Button(btn_frame, text="✕ 取消",
                                  font=("Microsoft YaHei", 12),
                                  bg="#FF5252", fg="#FFFFFF",
                                  activebackground="#FF7878", activeforeground="#FFFFFF",
                                  relief=FLAT, padx=20, pady=10, cursor="hand2",
                                  command=self.cancel_processing)

        # ============ 底部版权声明 ============
        footer_frame = Frame(main_frame, bg=self.COLORS['bg'])
        footer_frame.pack(side=BOTTOM, pady=(20, 8), fill=X)
        Label(footer_frame, text="📧 如有疑问或建议，请联系：2291595496@qq.com",
              font=("Microsoft YaHei", 10),
              bg=self.COLORS['bg'], fg=self.COLORS['text_secondary']).pack()

    # ---- 模式切换 ----
    def switch_mode(self, mode):
        self.current_mode = mode
        if mode == "image":
            self.img_card.config(bg=self.COLORS['primary'])
            self.img_card_sub.config(text="● 当前激活",
                                      bg=self.COLORS['primary'], fg=self.COLORS['text'])
            for w in self.img_card.winfo_children():
                w.config(bg=self.COLORS['primary'])
            self.vid_card.config(bg=self.COLORS['bg_card'])
            self.vid_card_sub.config(text="点击切换",
                                      bg=self.COLORS['bg_card'], fg=self.COLORS['text_secondary'])
            for w in self.vid_card.winfo_children():
                w.config(bg=self.COLORS['bg_card'])
            self.folder_label.config(text="📁 选择图片文件夹")
            # 切回图片模式：恢复本地AI模型 + 所有选项默认勾选
            self.ai_mode_var.set("local")
            self.on_ai_mode_change()
            self.classify_var.set(True)
            self.rename_var.set(True)
            self.deduplicate_var.set(True)
        else:
            self.vid_card.config(bg=self.COLORS['video_active'])
            self.vid_card_sub.config(text="● 当前激活",
                                      bg=self.COLORS['video_active'], fg=self.COLORS['text'])
            for w in self.vid_card.winfo_children():
                w.config(bg=self.COLORS['video_active'])
            self.img_card.config(bg=self.COLORS['bg_card'])
            self.img_card_sub.config(text="点击切换",
                                      bg=self.COLORS['bg_card'], fg=self.COLORS['text_secondary'])
            for w in self.img_card.winfo_children():
                w.config(bg=self.COLORS['bg_card'])
            self.folder_label.config(text="📁 选择视频文件夹")
            # 需求1：视频模式自动切换到在线API
            self.ai_mode_var.set("online")
            self.on_ai_mode_change()
            # 需求2：视频模式下去重默认不勾选
            self.deduplicate_var.set(False)

    # ---- AI 模式切换 ----
    def on_ai_mode_change(self):
        self.ai_mode = self.ai_mode_var.get()
        if self.ai_mode == "online":
            self.token_frame.pack(side=LEFT, padx=(10, 0))
            self._set_status("🌐 在线模式：通过 HuggingFace API 调用 BLIP（免费）", self.COLORS['online_active'])
        else:
            self.token_frame.pack_forget()
            threading.Thread(target=self.check_ai_model, daemon=True).start()
        # 同步更新处理器
        self.hf_token = self.token_entry.get().strip()
        self.image_processor.ai_mode = self.ai_mode
        self.image_processor.hf_token = self.hf_token
        self.video_processor.ai_mode = self.ai_mode
        self.video_processor.hf_token = self.hf_token
        self.video_processor.image_proc.ai_mode = self.ai_mode
        self.video_processor.image_proc.hf_token = self.hf_token

    # ---- 其他方法 ----
    def log(self, msg, msg_type="info"):
        print(msg)

    def browse_folder(self):
        title = "选择视频文件夹" if self.current_mode == "video" else "选择图片文件夹"
        folder = filedialog.askdirectory(title=title)
        if folder:
            # 需求3：视频模式下校验文件夹内是否有视频文件
            if self.current_mode == "video":
                def validate_videos():
                    source_path = Path(folder)
                    has_video = False
                    for ext in VideoProcessor.SUPPORTED_FORMATS:
                        if list(source_path.rglob(f"*{ext}")) or list(source_path.rglob(f"*{ext.upper()}")):
                            has_video = True
                            break
                    if not has_video:
                        self.root.after(0, lambda: messagebox.showwarning("警告", "选定的文件夹内未找到视频文件！"))
                        self.root.after(0, lambda: self.folder_path.set(""))
                    else:
                        self.root.after(0, lambda: self.folder_path.set(folder))
                threading.Thread(target=validate_videos, daemon=True).start()
            else:
                self.folder_path.set(folder)

    def on_option_toggle(self):
        if self.rename_var.get() and self.ai_mode == "local":
            status_text = self.status_label.cget("text")
            if "未安装" in status_text or "检查失败" in status_text:
                messagebox.showinfo(
                    "提示",
                    "本地 AI 模型尚未安装。\n\n"
                    "推荐方案：\n"
                    "① 切换为「在线API」模式（免费，无需下载）\n"
                    "② 或下载安装本地 BLIP 模型（约1GB）\n\n"
                    "在线模式无需任何安装，建议优先尝试！"
                )

    def start_processing(self):
        folder = self.folder_path.get().strip()
        if not folder:
            messagebox.showwarning("警告", f"请先选择{'视频' if self.current_mode == 'video' else '图片'}文件夹！")
            return
        if not Path(folder).exists():
            messagebox.showerror("错误", "文件夹不存在！")
            return
        if not (self.deduplicate_var.get() or self.classify_var.get() or self.rename_var.get()):
            messagebox.showwarning("警告", "请至少选择一个功能！")
            return

        # 更新 token
        self.hf_token = self.token_entry.get().strip()
        self.image_processor.ai_mode = self.ai_mode_var.get()
        self.image_processor.hf_token = self.hf_token
        self.video_processor.ai_mode = self.ai_mode_var.get()
        self.video_processor.hf_token = self.hf_token
        self.video_processor.image_proc.ai_mode = self.ai_mode_var.get()
        self.video_processor.image_proc.hf_token = self.hf_token

        self.progress_var.set(0)
        self.progress_label.config(text="")
        self.cancel_requested = False
        self.was_cancelled = False
        self.progress_frame.pack(fill=X, pady=(10, 0))
        self.start_btn.config(state=DISABLED, text="🚀 处理中...")
        self.cancel_btn.pack(side=LEFT, padx=(10, 0))

        threading.Thread(target=self._process_worker, args=(folder,), daemon=True).start()

    def _process_worker(self, folder):
        self.root.after(0, lambda: self._update_progress(0, "准备中", ""))
        options = {
            'deduplicate': self.deduplicate_var.get(),
            'classify': self.classify_var.get(),
            'rename': self.rename_var.get()
        }

        def on_progress(current, total, step_name, file_name=""):
            if getattr(self, 'cancel_requested', False):
                return
            pct = int(current / total * 100) if total > 0 else 0
            self.root.after(0, lambda p=pct, s=step_name, f=file_name: self._update_progress(p, s, f))

        try:
            if self.current_mode == "video":
                success = self.video_processor.process(
                    folder, options,
                    progress_callback=on_progress,
                    cancel_check=lambda: getattr(self, 'cancel_requested', False)
                )
            else:
                success = self.image_processor.process(
                    folder, options,
                    progress_callback=on_progress,
                    cancel_check=lambda: getattr(self, 'cancel_requested', False)
                )
            self.root.after(0, lambda s=success: self._on_complete(s))
        except KeyboardInterrupt:
            self.root.after(0, lambda: self._on_complete(False))
        except Exception as e:
            self.root.after(0, lambda err=str(e): self._on_complete(False, err))

    def _update_progress(self, pct, step_name, file_name):
        self.progress_var.set(pct)
        if step_name:
            self.start_btn.config(text=f"🚀 {step_name} [{pct}%]")
        if file_name:
            self.progress_label.config(text=file_name)
        elif step_name:
            self.progress_label.config(text=step_name)

    def _on_complete(self, success, error_msg=None):
        self.progress_var.set(100)
        self.start_btn.config(state=NORMAL, text="🚀 开始处理")
        self.progress_label.config(text="")
        self.cancel_btn.pack_forget()
        self.progress_frame.pack_forget()
        mode_cn = "视频" if self.current_mode == "video" else "图片"
        if success:
            messagebox.showinfo("完成", f"✅ {mode_cn}处理完成！\n\n请检查目标文件夹查看结果。")
        elif self.was_cancelled:
            self.was_cancelled = False
            self._set_status("⚠️ 处理已取消", self.COLORS['warning'])
        else:
            messagebox.showerror("错误", f"处理失败：\n{error_msg or '未知错误'}")

    def run(self):
        self.root.mainloop()


# ============ 入口 ============

if __name__ == "__main__":
    gui = ModernGUI()
    gui.run()
