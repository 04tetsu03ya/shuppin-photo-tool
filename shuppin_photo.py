#!/usr/bin/env python3
"""
出品写真 自動加工ツール（ヤフオク / メルカリ / ラクマ用）

フォルダ内の写真をまとめて処理します:
  1. 背景を切り抜いて真っ白にする（AIで商品だけを残す）
  2. 商品が中央に来るように余白をそろえる
  3. 正方形（デフォルト 1200x1200）の JPEG で保存する

使い方:
  python shuppin_photo.py 入力フォルダ 出力フォルダ

オプション例:
  --size 1080          出力サイズ（正方形の一辺, px）
  --margin 0.08        商品のまわりの余白（一辺に対する割合）
  --ratio 4:3          正方形以外にしたい場合（横:縦）
  --keep-bg            背景は消さずに切り出し・リサイズだけ
  --shadow             商品の下にうっすら影をつける
  --model isnet-general-use   切り抜きAIモデル（下記参照）
  --pair               表・裏の2枚を横に並べて1枚にまとめる（長いパンツ等）
  --gap 0.04           --pair 時の2枚の間隔（一辺に対する割合）
  --no-refine          股下などのすき間に残った背景を消す処理をオフにする

--pair の組み合わせ方:
  ・ファイル名の末尾が 表/裏, front/back, _f/_b のものは同じ名前同士でペアにします
      例) pants01_表.jpg + pants01_裏.jpg → pants01.jpg
  ・それ以外はファイル名順に2枚ずつペアにします（1枚目+2枚目, 3枚目+4枚目…）
  ・余った1枚は通常どおり1枚で処理します

初回のみ切り抜き用AIモデル（約180MB）を自動ダウンロードします。

必要なもの:
  pip install onnxruntime pillow numpy scipy
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif", ".hif", ".bmp", ".tif", ".tiff"}
HEIC_EXTS = {".heic", ".heif", ".hif"}

# iPhone の HEIC 写真を、普通の画像と同じように開けるようにする（撮影日時の読み取りにも必要）
try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
    HEIC_OK = True
except Exception:
    HEIC_OK = False


def load_image(path: Path) -> Image.Image:
    if path.suffix.lower() in HEIC_EXTS and not HEIC_OK:
        raise RuntimeError("HEIC を読むには `pip install pillow-heif` が必要です")
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)  # スマホ写真の向きを補正（HEIC は読み込み時に補正済み）
    return img.convert("RGB")


# ── 切り抜きAI（onnxruntime で直接実行） ──────────────────────────
MODELS = {
    # 名前: (URL, md5, 平均, 標準偏差, sigmoid を通すか, 目安サイズMB)
    "isnet-general-use": (
        "https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx",
        "fc16ebd8b0c10d971d3513d564d01e29", (0.5, 0.5, 0.5), (1.0, 1.0, 1.0), False, 180),
    "birefnet-general": (
        "https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-general-epoch_244.onnx",
        "7a35a0141cbbc80de11d9c9a28f52697", (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), True, 970),
}
BUNDLED_MODEL_DIRS: list = []  # アプリ版が同梱モデルの場所を登録する


def model_home() -> Path:
    import os
    d = Path(os.getenv("SHUPPIN_MODEL_HOME", Path.home() / ".shuppin_photo" / "models"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def model_path(name: str, progress=None) -> Path:
    """モデルファイルの場所を返す。無ければダウンロードする"""
    import hashlib
    import urllib.request
    if name not in MODELS:
        raise ValueError(f"不明なモデル: {name}（使えるもの: {', '.join(MODELS)}）")
    url, md5, *_ = MODELS[name]
    fname = f"{name}.onnx"
    for d in [*BUNDLED_MODEL_DIRS, model_home(), Path.home() / ".rembg" / "models" / name]:
        f = Path(d) / fname
        if f.exists():
            return f
    dst = model_home() / fname
    tmp = dst.with_suffix(".part")
    try:
        with urllib.request.urlopen(url, context=_ssl_context(), timeout=60) as r, open(tmp, "wb") as fh:
            total = int(r.headers.get("Content-Length") or 0)
            done = 0
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                fh.write(chunk)
                done += len(chunk)
                if progress and total:
                    progress(min(1.0, done / total))
    except Exception as e:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            "切り抜きAI（高精度）のダウンロードに失敗しました。インターネット接続を確認してください。"
            "会社のネットワークやセキュリティソフトが通信を止めている場合もあります。"
            "「標準」の精度ならダウンロードなしで使えます。\n（詳細: " + str(e) + "）") from None
    h = hashlib.md5()
    with open(tmp, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != md5:
        tmp.unlink(missing_ok=True)
        raise RuntimeError("モデルのダウンロードが壊れています。もう一度お試しください")
    tmp.replace(dst)
    return dst


def _ssl_context():
    """パソコンに登録されている証明書を使って安全に接続する（セキュリティソフト等にも対応）"""
    import ssl
    try:
        import truststore
        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except Exception:
        pass
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


class Segmenter:
    """商品（前景）のマスクを推定する"""

    def __init__(self, name: str = "isnet-general-use", progress=None):
        import onnxruntime as ort
        self.name = name
        _, _, self.mean, self.std, self.sigmoid, _ = MODELS[name]
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.sess = ort.InferenceSession(str(model_path(name, progress)), opts,
                                         providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name

    def predict_raw(self, img: Image.Image) -> np.ndarray:
        """AIの生の出力（1024x1024, 0-255）。キャッシュして使い回せる"""
        im = np.asarray(img.convert("RGB").resize((1024, 1024), Image.LANCZOS), dtype=np.float32)
        im = im / max(float(im.max()), 1e-6)
        im = (im - np.array(self.mean, np.float32)) / np.array(self.std, np.float32)
        x = im.transpose(2, 0, 1)[None].astype(np.float32)
        pred = self.sess.run(None, {self.input_name: x})[0][:, 0, :, :]
        if self.sigmoid:
            pred = 1 / (1 + np.exp(-pred))
        mi, ma = float(pred.min()), float(pred.max())
        pred = np.squeeze((pred - mi) / max(ma - mi, 1e-6))
        return (pred * 255).astype("uint8")

    def predict(self, img: Image.Image, raw: np.ndarray | None = None) -> Image.Image:
        if raw is None:
            raw = self.predict_raw(img)
        return Image.fromarray(raw, mode="L").resize(img.size, Image.LANCZOS)


def new_session(name: str = "isnet-general-use", progress=None) -> Segmenter:
    return Segmenter(name, progress)


WORK_SIDE = 1600  # 切り抜きの計算はこの大きさで行い、最後になめらかに拡大する


def _morph(op: str, m: np.ndarray, r: int) -> np.ndarray:
    """写真のふちで欠けないように、ふちを延長してから開閉処理する"""
    from scipy import ndimage
    pad = r + 2
    mp = np.pad(m, pad, mode="edge")
    f = ndimage.binary_opening if op == "open" else ndimage.binary_closing
    return f(mp, structure=_disk(r))[pad:-pad, pad:-pad]


def _disk(r: int) -> np.ndarray:
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r


def make_mask(img: Image.Image, session: Segmenter, raw: np.ndarray | None = None,
              refine: bool = True) -> Image.Image:
    """商品部分=255, 背景=0 のマスク（ふちは なめらか）を元の写真サイズで返す"""
    from scipy import ndimage
    work = img if max(img.size) <= WORK_SIDE else img.resize(_fit(img.size, WORK_SIDE), Image.LANCZOS)
    soft0 = np.asarray(session.predict(work, raw)).astype(np.float32)
    soft = ndimage.gaussian_filter(soft0, sigma=1.0)
    # AIが確信している部分＋それにつながる「半分くらい自信がある部分」（タグ・ラベル等）
    sure = soft >= 127
    maybe = soft >= 55
    lab, _ = ndimage.label(maybe)
    ids = np.unique(lab[sure])
    hard = np.isin(lab, ids[ids > 0]) if sure.any() else sure
    initial = hard
    hard = clean_mask(hard)
    bg_removed = np.zeros_like(hard)
    if refine:
        refined = refine_gaps(work, hard, soft)
        removed = hard & ~refined
        if removed.any():
            # すき間を消したあと、ふちを軽く整える（消した背景は戻さない）
            sm = ndimage.gaussian_filter(refined.astype(np.float32), sigma=max(1.0, max(hard.shape) * 0.001))
            hard = (sm >= 0.5) & ~removed
        bg_removed |= removed
        before = hard
        hard = edge_cleanup(work, hard, soft)
        bg_removed |= before & ~hard
        hard = _morph("open", hard, 1)
    hook_x = find_hanger_hook(hard, soft0)
    hard = restore_thin(initial, hard, soft, bg_removed, work, soft0)
    hanger = hook_x is not None
    if hanger:
        hard = remove_hanger(hard, soft0, hook_x)
    out = upscale_mask(hard, img.size)
    out.info["hanger"] = hanger
    return out


def restore_thin(initial: np.ndarray, hard: np.ndarray, soft: np.ndarray, bg_removed: np.ndarray,
                 img: Image.Image | None = None, soft0: np.ndarray | None = None) -> np.ndarray:
    """ふちを整える処理で消えてしまった細い部分（ひも・ストラップ・タグの糸など）を戻す。
    AIが商品と見ていて、服につながっていて、細長いものだけ。背景の色だと分かって消した所は戻さない。
    高精度モデルは細いひもへの反応が弱く途切れやすいので、弱い反応も拾い、少しの切れ目はつなぐ"""
    from scipy import ndimage
    if not hard.any():
        return hard
    s0 = soft if soft0 is None else soft0
    cand = (initial | (s0 >= 45)) & ~hard & ~bg_removed
    n = max(hard.shape)
    gap = max(2, round(n * 0.003))
    # 少し離れたかけら同士も1本のひもとして扱う
    grp, _ = ndimage.label(ndimage.binary_dilation(cand, iterations=gap) & ~hard | cand,
                           structure=np.ones((3, 3)))
    grp = np.where(cand, grp, 0)
    touch = ndimage.binary_dilation(hard, iterations=gap + 1)
    keep = []
    for i, sl in enumerate(ndimage.find_objects(grp), start=1):
        if sl is None:
            continue
        comp = grp[sl] == i
        if not (comp & touch[sl]).any():
            continue
        h_, w_ = comp.shape
        area = comp.sum()
        length = max(h_, w_)
        # 細長い（長さが写真の1.2%以上、太さは長さの1/3以下）
        if length >= n * 0.012 and area <= length * max(3.0, length / 3):
            keep.append(i)
    if keep:
        kept = np.isin(grp, keep)
        # 切れ目をつなぐ（つないだ所も、背景の色なら下で外す）
        bridged = _morph("close", kept | hard, gap) & ndimage.binary_dilation(kept, iterations=gap)
        out = hard | kept | bridged
    else:
        out = hard.copy()
    out = out | (_morph("close", out, 1) & initial)
    # 戻した所＋「穴埋め」でふさいだ所（AIははっきり背景と見ている所）
    added = (out & ~hard) | (out & ~initial & (soft < 30))
    if img is not None and added.any():
        # ひもの間に入りこんだ背景（壁・台）は戻さない：まわりの背景の色に近い所を外す
        arr = np.asarray(img.convert("RGB"), dtype=np.float32)
        ring = ndimage.binary_dilation(out, iterations=max(3, round(n * 0.006))) & ~out
        sig = n * 0.02
        den = ndimage.gaussian_filter(ring.astype(np.float32), sig)
        bg = np.stack([ndimage.gaussian_filter(np.where(ring, arr[..., c], 0), sig) for c in range(3)], -1)
        bg = bg / np.maximum(den, 1e-4)[..., None]
        near_bg = (np.linalg.norm(arr - bg, axis=2) < 35) & (den > 1e-3)
        out &= ~(added & near_bg)
    return out


def find_hanger_hook(hard: np.ndarray, soft: np.ndarray):
    """服の上のふちにハンガーのフック（AIが見つけた細い縦の線）があれば、その横位置を返す。なければ None"""
    from scipy import ndimage
    if not hard.any():
        return None
    H, W = hard.shape
    if soft.shape != hard.shape:
        soft = np.asarray(Image.fromarray(soft.astype(np.uint8)).resize((W, H), Image.BILINEAR))
    rows = np.flatnonzero(hard.any(axis=1))
    cols = np.flatnonzero(hard.any(axis=0))
    y_top, y_bot = rows[0], rows[-1]
    x0, x1 = cols[0], cols[-1]
    bw, bh = x1 - x0 + 1, y_bot - y_top + 1
    if bw < 20 or bh < 20:
        return None
    # フックを探す：服の上端より上で、AIの反応が「細い縦の線」になっている所。
    # 高精度モデルはフックへの反応が弱いので、まわりより少しでも高い細い筋を探す
    band_top = max(0, y_top - int(bh * 0.08))
    if y_top - band_top < 3:
        return None
    zone = soft[band_top:y_top].astype(np.float32)
    win = max(5, int(bw * 0.06)) | 1
    base = ndimage.median_filter(zone, size=(1, win))
    ridge = (zone - base >= 12) & (zone >= 20)
    cx0, cx1 = int((x0 + x1) / 2 - bw * 0.25), int((x0 + x1) / 2 + bw * 0.25)
    ridge[:, :max(0, cx0)] = False
    ridge[:, cx1 + 1:] = False
    colsum = ridge.sum(axis=0).astype(np.float32)
    if colsum.max() <= 0:
        return None
    half = max(1, int(bw * 0.012))
    near = ndimage.uniform_filter1d(colsum, 2 * half + 1) * (2 * half + 1)
    x_star = int(np.argmax(near))
    rows_hit = ridge[:, max(0, x_star - half):x_star + half + 1].any(axis=1)
    # 筋の幅が細い（同じ行で広がっていない）
    width = ridge[:, max(0, x_star - 3 * half):x_star + 3 * half + 1].sum(axis=1)
    thin = np.median(width[rows_hit]) <= max(4, bw * 0.03) if rows_hit.any() else False
    # 筋が服の上端の近くまで届いている
    reaches = rows_hit[-max(2, len(rows_hit) // 4):].any()
    hook_x = x_star if (rows_hit.mean() >= 0.5 and thin and reaches) else None
    return hook_x


def remove_hanger(hard: np.ndarray, soft: np.ndarray, hook_x: int | None = None) -> np.ndarray:
    """ハンガーに掛けて撮った写真で、服の上に出ているハンガー（フック＋えりの上の山）を消す。
    ・服の上のふちに細いフック（AIが見つけた細い縦の線）があるときだけ動く
    ・フックの下にある山が、左右の「くぼみ」で服とはっきり分かれていれば、その山を消す"""
    from scipy import ndimage
    if not hard.any():
        return hard
    H, W = hard.shape
    rows = np.flatnonzero(hard.any(axis=1))
    cols = np.flatnonzero(hard.any(axis=0))
    y_top, y_bot = rows[0], rows[-1]
    x0, x1 = cols[0], cols[-1]
    bw, bh = x1 - x0 + 1, y_bot - y_top + 1
    if bw < 20 or bh < 20:
        return hard
    if hook_x is None:
        hook_x = find_hanger_hook(hard, soft)
    if hook_x is None:
        return hard
    out = hard.copy()
    # 2) フックの下の山を探す（上端の高さ top(x) のくぼみで区切る）
    top = np.where(hard.any(axis=0), hard.argmax(axis=0), H).astype(np.float32)
    top = ndimage.median_filter(top, size=max(3, int(bw * 0.01) | 1))
    reach = int(bw * 0.25)
    near = top[max(0, hook_x - int(bw * 0.03)):hook_x + int(bw * 0.03) + 1]
    if near.size and near.min() < H:
        yb = float(near.min())
        depth_min = bh * 0.012

        def notch(direction):
            best_y, best_x = yb, None
            for step in range(1, reach):
                x = hook_x + direction * step
                if x < 0 or x >= W or top[x] >= H:
                    return None
                if top[x] > best_y:
                    best_y, best_x = top[x], x
                elif best_x is not None and best_y - yb >= depth_min and top[x] < best_y - depth_min * 0.5:
                    return best_x, best_y  # くぼみを越えて、また上がった
            return None

        left, right = notch(-1), notch(1)
        if left and right and (right[0] - left[0]) <= bw * 0.4:
            (xl, yl), (xr, yr) = left, right
            xs = np.arange(xl, xr + 1)
            line = np.interp(xs, [xl, xr], [yl, yr])
            yy = np.arange(H)[:, None]
            cut = yy < line[None, :]
            out[:, xl:xr + 1] &= ~cut
    # 3) 消したあと服から離れて残った小さなかけら（フックの残りなど）を消す
    lab, k = ndimage.label(out)
    if k > 1:
        areas = ndimage.sum(out, lab, index=np.arange(1, k + 1))
        out = np.isin(lab, np.flatnonzero(areas >= areas.max() * 0.002) + 1)
    return out


def clean_mask(hard: np.ndarray) -> np.ndarray:
    """ふちのギザギザ・点々のゴミ・小さな穴を取り除く（タグなど服につながった物は残す）"""
    from scipy import ndimage
    if not hard.any():
        return hard
    n = max(hard.shape)
    # 1) 商品から離れた物を消す
    #    ・服にくっついている／すぐそばの物（タグ・紐など）は残す
    #    ・大きな部品（腕時計ベルトの2本目など、いちばん大きい部分の15%以上）は離れていても残す
    #    ・小さくて離れている物（写り込んだ小物・布の端・ゴミ）は消す
    lab, k = ndimage.label(hard)
    if k > 1:
        areas = ndimage.sum(hard, lab, index=np.arange(1, k + 1))
        main = lab == (int(np.argmax(areas)) + 1)
        dist = ndimage.distance_transform_edt(~main)
        near = n * 0.015
        keep = [i + 1 for i, a in enumerate(areas)
                if a >= areas.max() * 0.15 or (a >= areas.max() * 0.0005 and dist[lab == i + 1].min() <= near)]
        hard = np.isin(lab, keep)
    # 2) 服の中の小さな穴（点々）を埋める
    holes = ndimage.binary_fill_holes(hard) & ~hard
    lab, k = ndimage.label(holes)
    if k:
        areas = ndimage.sum(holes, lab, index=np.arange(1, k + 1))
        small = np.flatnonzero(areas < hard.sum() * 0.003) + 1
        hard = hard | np.isin(lab, small)
    # 3) 輪郭をなめらかに（小さなトゲ・欠けをならす）
    r = max(1, round(n * 0.0025))
    hard = _morph("open", hard, r)
    hard = _morph("close", hard, r)
    # 4) さらに輪郭のガタつきをぼかして整える
    sm = ndimage.gaussian_filter(hard.astype(np.float32), sigma=max(1.0, n * 0.0015), mode="nearest")
    return sm >= 0.5


def upscale_mask(hard: np.ndarray, size) -> Image.Image:
    """作業サイズのマスクを、元の写真サイズへなめらかに拡大（ふちは1〜2pxだけ柔らかく）"""
    from scipy import ndimage
    m = Image.fromarray(hard.astype(np.uint8) * 255).resize(size, Image.BILINEAR)
    a = np.asarray(m).astype(np.float32)
    scale = max(size) / max(hard.shape)
    a = ndimage.gaussian_filter(a, sigma=max(0.6, scale * 0.5))
    a = np.clip((a - 128) * 1.6 + 128, 0, 255)  # ふちの柔らかさは細く保つ
    return Image.fromarray(a.astype(np.uint8))


def edge_cleanup(img: Image.Image, hard: np.ndarray, soft: np.ndarray | None = None) -> np.ndarray:
    """輪郭ぞいに残った「背景色の細い切れ端」（すき間の先端・ふちの影の帯など）を消す。
    近くの背景の色と近くの服の色を比べ、背景に近い“細い”部分だけを消す（タグなど大きな物は残す）"""
    from scipy import ndimage
    n = max(hard.shape)
    r = max(2, round(n * 0.003))
    arr = ndimage.gaussian_filter(np.asarray(img, dtype=np.float32), sigma=(1.0, 1.0, 0))
    out = ~hard
    ring_in = hard & ndimage.binary_dilation(out, structure=_disk(r * 4))
    if not ring_in.any() or out.sum() < 1000:
        return hard
    sig = n * 0.02

    def local_mean(sel):
        w = ndimage.gaussian_filter(sel.astype(np.float32), sig) + 1e-6
        return np.stack([ndimage.gaussian_filter(arr[..., c] * sel, sig) / w for c in range(3)], -1)

    bg_l = local_mean(out & ~ndimage.binary_dilation(hard, iterations=2))
    fg_l = local_mean(hard & ~ring_in)
    d_bg = np.linalg.norm(arr - bg_l, axis=2)
    d_fg = np.linalg.norm(arr - fg_l, axis=2)
    contrast = np.linalg.norm(bg_l - fg_l, axis=2)
    cand = ring_in & (d_bg < d_fg * 0.7) & (contrast > 30)
    # 細い部分だけ（太い塊＝タグ等は残す）
    thin = cand & ~_morph("open", cand, r * 2)
    # 外の背景とつながっているものだけ
    lab, _ = ndimage.label(thin | out)
    ids = np.unique(lab[out])
    thin &= np.isin(lab, ids[ids > 0])
    # 背景色っぽい部分が内側まで「かたまり」で続いている＝タグ等の物体。消さない
    if thin.any():
        bglike = hard & (d_bg < d_fg * 0.7) & (contrast > 30)
        core = _morph("open", bglike, r * 2)
        if core.any():
            lab, _ = ndimage.label(bglike)
            ids = np.unique(lab[core])
            thin &= ~np.isin(lab, ids[ids > 0])
    # AIが「商品の一部」と確信している所（タグ・ラベル等）は消さない
    if soft is not None and thin.any():
        lab, k = ndimage.label(thin)
        means = ndimage.mean(soft, lab, index=np.arange(1, k + 1))
        thin &= np.isin(lab, np.flatnonzero(np.asarray(means) < 215) + 1)
    return hard & ~thin


def refine_gaps(img: Image.Image, hard: np.ndarray, soft: np.ndarray | None = None) -> np.ndarray:
    """パンツの股下や、袖と胴のすき間など「AIが商品扱いした背景」を消す。
    ・背景とほぼ同じ色で、外の背景とつながっている部分だけが対象
    ・消すのは「服にはさまれたすき間」か「ふちの細い帯（影など）」だけ。
      タグのように外に張り出した物は、背景と同じ色でも消さない"""
    from scipy import ndimage
    arr = ndimage.gaussian_filter(np.asarray(img, dtype=np.float32), sigma=(1.5, 1.5, 0))
    n = max(hard.shape)
    outside = ~ndimage.binary_dilation(hard, iterations=2)
    if outside.sum() < 1000 or not hard.any():
        return hard
    # 服のすぐ外側（帯状）の色を「その場所の背景色」とする（床・板・マットが混ざっていてもOK）
    ring = outside & ndimage.binary_dilation(hard, structure=_disk(max(3, round(n * 0.02))))
    if ring.sum() < 500:
        return hard
    sig = n * 0.03
    w = ndimage.gaussian_filter(ring.astype(np.float32), sig) + 1e-6
    bg_l = np.stack([ndimage.gaussian_filter(arr[..., ch] * ring, sig) / w for ch in range(3)], -1)
    dist = np.linalg.norm(arr - bg_l, axis=2)
    noise = float(np.percentile(dist[ring], 75))
    thresh = float(np.clip(noise * 2.0, 12, 30))  # 厳しめ：背景とほぼ同じ色だけ
    cand = (dist < thresh) & hard
    # 商品自体が背景と似た色（白い服を白い床で撮った等）なら何もしない
    if cand.sum() > hard.sum() * 0.25:
        return hard
    n = max(hard.shape)
    lab, k = ndimage.label(cand)
    if not k:
        return hard
    garment = hard & ~cand
    out_touch = ndimage.binary_dilation(~hard, iterations=1)
    gar_touch = ndimage.binary_dilation(garment, iterations=1)
    remove = np.zeros_like(hard)
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        # 少し広げた範囲で計算（速さのため）
        y0, y1 = max(0, sl[0].start - 3), min(hard.shape[0], sl[0].stop + 3)
        x0, x1 = max(0, sl[1].start - 3), min(hard.shape[1], sl[1].stop + 3)
        reg = lab[y0:y1, x0:x1] == i
        edge = ndimage.binary_dilation(reg, iterations=1) & ~reg
        t_out = (edge & out_touch[y0:y1, x0:x1] & ~hard[y0:y1, x0:x1]).sum()
        if t_out == 0:
            continue  # 外とつながっていない＝服の柄など。消さない
        t_gar = (edge & gar_touch[y0:y1, x0:x1] & garment[y0:y1, x0:x1]).sum()
        frac = t_gar / max(1, t_gar + t_out)
        thick = ndimage.distance_transform_edt(np.pad(reg, 1))[1:-1, 1:-1].max()
        is_gap = frac >= 0.6                 # 服にはさまれたすき間
        is_band = thick <= n * 0.006        # ふちに沿った細い帯
        # AIが「商品の一部」と確信している所（タグ・ラベル等）は消さない
        sure = soft is not None and float(soft[y0:y1, x0:x1][reg].mean()) >= 200
        if (is_gap or is_band) and not sure:
            remove[y0:y1, x0:x1] |= reg
    return hard & ~remove


def bbox_from_mask(mask: Image.Image, thresh: int = 20):
    arr = np.asarray(mask)
    ys, xs = np.where(arr > thresh)
    if len(xs) == 0:
        return None
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def parse_ratio(s: str):
    w, h = s.split(":")
    return float(w), float(h)


def rotate_img(img: Image.Image, rotation: int) -> Image.Image:
    """時計回りに rotation 度（0/90/180/270）回す"""
    r = rotation % 360
    if r == 90:
        return img.transpose(Image.ROTATE_270)
    if r == 180:
        return img.transpose(Image.ROTATE_180)
    if r == 270:
        return img.transpose(Image.ROTATE_90)
    return img


def rotate_raw(raw: np.ndarray, rotation: int) -> np.ndarray:
    return np.rot90(raw, k=-(rotation % 360) // 90).copy()


def capture_time(path: Path) -> float:
    """撮影日時（Exif）。無ければファイルの更新日時"""
    try:
        with Image.open(path) as im:
            ex = im.getexif()
            dt = ex.get_ifd(0x8769).get(36867) or ex.get(306)
            if dt:
                import datetime as _dt
                return _dt.datetime.strptime(str(dt).strip()[:19], "%Y:%m:%d %H:%M:%S").timestamp()
    except Exception:
        pass
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def analyze(path: Path, session: Segmenter | None, auto_rotate: bool = True) -> dict:
    """一覧に表示する前の下調べ：AIマスク（キャッシュ用）、向き、サムネイル"""
    import orientation
    img = load_image(path)
    info = {"size": img.size, "raw": None, "rotation": 0, "kind": None, "confident": False, "closeup": False}
    if session is not None:
        raw = session.predict_raw(img)
        info["raw"] = raw
        small = img.resize(_fit(img.size, 600), Image.BILINEAR)
        mimg = make_mask(small, session, raw)
        m = np.asarray(mimg)
        prot = Image.fromarray(raw).resize(small.size, Image.BILINEAR)
        info["closeup"] = is_closeup(m, small, prot)
        if auto_rotate and not info["closeup"]:
            if mimg.info.get("hanger"):
                # ハンガーに掛けて撮った写真は、もともと正しい向き
                info.update({"rotation": 0, "kind": None, "confident": True})
            else:
                info.update(orientation.detect(m))
    thumb = img.copy()
    thumb.thumbnail((360, 360), Image.LANCZOS)
    info["thumb_orig"] = thumb.copy()
    if info["raw"] is not None:
        tm = Image.fromarray(info["raw"]).resize(thumb.size, Image.BILINEAR)
        thumb = Image.composite(thumb, Image.new("RGB", thumb.size, (255, 255, 255)), tm)
    info["thumb"] = thumb
    return info


def _fit(size, max_side):
    w, h = size
    s = max_side / max(w, h)
    return max(1, round(w * s)), max(1, round(h * s))


# ── アップ写真（素材感・ボタン・ジップなど） ─────────────────────────
def edge_board(img: Image.Image, protect: Image.Image | None = None, work: int = 600):
    """写真のふちから見つかる撮影台（白い板／黒いマット）の範囲を返す。
    戻り値：(台のマスク[作業サイズ], "white" / "black" / None)
    ・ふちの「明るい無彩色」または「とても暗い無彩色」を出発点に、くっきりした境目を越えずに広がる範囲
    ・服（色がある・模様の境目がある）には広がらない"""
    from scipy import ndimage
    small = img.resize(_fit(img.size, work), Image.BILINEAR)
    arr = ndimage.gaussian_filter(np.asarray(small, dtype=np.float32), sigma=(1.5, 1.5, 0))
    h, w = arr.shape[:2]
    L = arr.mean(axis=2)
    chroma = arr.max(axis=2) - arr.min(axis=2)
    g = np.zeros((h, w), np.float32)
    for ch in range(3):
        g = np.maximum(g, np.hypot(ndimage.sobel(arr[..., ch], 1), ndimage.sobel(arr[..., ch], 0)))
    b = max(3, int(min(h, w) * 0.02))
    border = np.zeros((h, w), bool)
    border[:b] = border[-b:] = True
    border[:, :b] = border[:, -b:] = True
    sure = None
    if protect is not None:
        sure = np.asarray(protect.resize((w, h), Image.BILINEAR)) >= 200
    bright = border & (L >= 165) & (chroma <= 30)
    dark = border & (L <= 55) & (chroma <= 18)
    if sure is not None:
        bright &= ~sure; dark &= ~sure
    if bright.sum() >= border.sum() * 0.05:
        mode, seed = "white", bright
        ref = np.median(arr[bright], axis=0)
    elif dark.sum() >= border.sum() * 0.25:
        mode, seed = "black", dark
        ref = np.median(arr[dark], axis=0)
    else:
        return np.zeros((h, w), bool), None
    d = np.linalg.norm(arr - ref, axis=2)
    # 台の色に近い（影で少し暗い・明るいのも可）、かつ、なめらかな所だけを通る
    if mode == "white":
        like = (d < 70) | ((chroma <= 14) & (L >= float(ref.mean()) * 0.55))
    else:
        like = (d < 40) & (chroma <= 22)
    passable = like & (g < 30)
    if sure is not None:
        passable &= ~sure
    lab, _ = ndimage.label(passable)
    ids = np.unique(lab[seed & passable])
    board = np.isin(lab, ids[ids > 0])
    return board, mode


def is_closeup(mask: np.ndarray, img: Image.Image | None = None, protect: Image.Image | None = None) -> bool:
    """アップ写真か：
    ・AIの切り抜きが画面いっぱい／2辺以上のふちにかかる（従来の判定）
    ・AIが商品のごく一部しか見つけられない（服が画面いっぱいで、AIが全体をつかめない）
    ・撮影台（背景）が写真のふちに少ししか写っていない"""
    m = mask > 127 if mask.dtype != bool else mask
    area = float(m.mean())
    # 服が写真のどのふちにもかかっていない＝全体が写っている（ハンガーで大きく写した写真など）
    edges = [m[:3].mean(), m[-3:].mean(), m[:, :3].mean(), m[:, -3:].mean()]
    if max(edges) <= 0.02 and area >= 0.04:
        return False
    if is_closeup_by_mask(m):
        return True
    if img is not None:
        board, mode = edge_board(img, protect, work=400)
        if mode is not None:
            return float(board.mean()) < 0.35
    return area < 0.04


def is_closeup_by_mask(mask: np.ndarray) -> bool:
    """服が画面いっぱい（2辺以上のふちにかかる・大きく写る）ならアップ写真とみなす"""
    m = mask > 127 if mask.dtype != bool else mask
    area = float(m.mean())
    edges = [m[:3].mean(), m[-3:].mean(), m[:, :3].mean(), m[:, -3:].mean()]
    top, bottom, left, right = (e > 0.15 for e in edges)
    touching = top + bottom + left + right
    # 隣り合う2辺（角）にかかる＝寄って撮った写真。上下だけ・左右だけは長い服の全体写真
    corner = (top or bottom) and (left or right)
    return area > 0.6 or touching >= 3 or (corner and sum(edges) >= 0.6)


def default_crop() -> tuple:
    """(中心x, 中心y, 一辺) … いずれも写真に対する割合。一辺は短い辺に対する割合"""
    return (0.5, 0.5, 1.0)


def crop_box(size, crop) -> tuple:
    w, h = size
    cx, cy, sz = crop
    side = max(16, min(w, h) * min(1.0, max(0.05, sz)))
    x0 = min(max(0, cx * w - side / 2), w - side)
    y0 = min(max(0, cy * h - side / 2), h - side)
    return int(round(x0)), int(round(y0)), int(round(x0 + side)), int(round(y0 + side))


def paint_edge_board(img: Image.Image, protect: Image.Image | None, bg_color: str = "auto") -> Image.Image:
    """アップ写真：ふちに写り込んだ撮影台だけを白（黒いマットなら黒）で塗る。服には触れない"""
    from scipy import ndimage
    board, mode = edge_board(img, protect, work=900)
    if mode is None or not board.any():
        return img
    h, w = board.shape
    # アップ写真の背景は「ふちに少し」。大きすぎるなら服を台と間違えている可能性が高いので塗らない
    if board.mean() > 0.45:
        return img
    r = max(2, round(max(h, w) * 0.004))
    board = _morph("open", board, r)
    board = _morph("close", board, r)
    lab, k = ndimage.label(board)
    if k:
        areas = ndimage.sum(board, lab, index=np.arange(1, k + 1))
        board = np.isin(lab, np.flatnonzero(areas >= h * w * 0.002) + 1)
    if not board.any():
        return img
    # 台の中の小さな点（板のつなぎ目・汚れ）も塗る。服の一部（AIが確信している所）は除く
    holes = ndimage.binary_fill_holes(board) & ~board
    lab, k = ndimage.label(holes)
    if k:
        areas = ndimage.sum(holes, lab, index=np.arange(1, k + 1))
        small_holes = np.isin(lab, np.flatnonzero(areas < h * w * 0.003) + 1)
        if protect is not None:
            small_holes &= ~(np.asarray(protect.resize((w, h), Image.BILINEAR)) >= 200)
        board |= small_holes
    color = {"white": 255, "black": 0}[mode] if bg_color == "auto" else (0 if bg_color == "black" else 255)
    a = np.asarray(Image.fromarray(board.astype(np.uint8) * 255).resize(img.size, Image.BILINEAR),
                   dtype=np.float32) / 255
    a = edge_fringe_alpha(img, a > 0.5, mode, protect)
    out = np.asarray(img, dtype=np.float32) * (1 - a[..., None]) + color * a[..., None]
    return Image.fromarray(out.clip(0, 255).astype(np.uint8))


def edge_fringe_alpha(img: Image.Image, board: np.ndarray, mode: str, protect: Image.Image | None) -> np.ndarray:
    """台と服の境目に残る「灰色のモヤ」（台の影・ぼけ）も塗る量を求める。
    境目の近くだけで、色のない（灰色の）ピクセルを、台の明るさと服の明るさの間のどこにあるかで塗り分ける。
    服（色がある所）・タグ（茶色っぽい紙）・AIが確信している所は塗らない"""
    from scipy import ndimage
    arr = np.asarray(img, dtype=np.float32)
    H, W = board.shape
    L = arr.mean(axis=2)
    chroma = arr.max(axis=2) - arr.min(axis=2)
    D = max(4, round(max(H, W) * 0.012))
    dist_board = ndimage.distance_transform_edt(~board)
    band = (dist_board > 0) & (dist_board <= D)
    if not band.any():
        return board.astype(np.float32)
    garment = dist_board > D
    s = D * 1.5

    def local_mean(sel):
        num = ndimage.gaussian_filter(np.where(sel, L, 0), s)
        den = ndimage.gaussian_filter(sel.astype(np.float32), s)
        return num / np.maximum(den, 1e-3), den

    Lb, _ = local_mean(board)
    Lg, gden = local_mean(garment)
    if mode == "white":
        t = (L - Lg) / np.maximum(Lb - Lg, 1.0)
    else:
        t = (Lg - L) / np.maximum(Lg - Lb, 1.0)
    # 台と服の明るさの差がはっきりしている所だけ（差が小さいと服を塗ってしまう）
    contrast = np.abs(Lb - Lg) >= 60
    fringe = band & contrast & (gden > 0.02) & (chroma <= 10)
    if protect is not None:
        fringe &= np.asarray(protect.resize((W, H), Image.BILINEAR)) < 230
    # 境目から台までつながっている所だけ（服の中の灰色の部分は塗らない）
    lab, _ = ndimage.label(fringe | board)
    ids = np.unique(lab[board])
    fringe &= np.isin(lab, ids[ids > 0])
    af = np.where(fringe, np.clip((t - 0.15) / 0.6, 0, 1), 0).astype(np.float32)
    a = np.maximum(board.astype(np.float32), af)
    # ふちをほんの少しだけなめらかに
    return np.clip(ndimage.gaussian_filter(a, 0.8), 0, 1)


def blacken_board(img: Image.Image, protect: Image.Image | None = None) -> Image.Image:
    """暗い撮影台（黒いマットなど）が写り込んだアップ写真：台の部分を真っ黒にする"""
    inv = Image.fromarray(255 - np.asarray(img))
    out = whiten_board(inv, protect)
    return Image.fromarray(255 - np.asarray(out))


def whiten_board(img: Image.Image, protect: Image.Image | None = None) -> Image.Image:
    """写り込んだ白い板・白い床（写真のふちにつながっている部分）だけを白くする。
    タグ（色つきの紙）や服は残す"""
    from scipy import ndimage
    work = img if max(img.size) <= 1200 else img.resize(_fit(img.size, 1200), Image.LANCZOS)
    arr = ndimage.gaussian_filter(np.asarray(work, dtype=np.float32), sigma=(2, 2, 0))
    h, w = arr.shape[:2]
    L = arr.mean(axis=2)
    chroma = arr.max(axis=2) - arr.min(axis=2)
    bright_neutral = (L >= 170) & (chroma <= 25)
    b = max(3, int(min(h, w) * 0.02))
    border = np.zeros((h, w), bool)
    border[:b] = border[-b:] = True
    border[:, :b] = border[:, -b:] = True
    seed = border & bright_neutral
    if seed.sum() < border.sum() * 0.05:
        return img  # 白い板が写っていない
    board = np.median(arr[seed], axis=0)
    d = np.linalg.norm(arr - board, axis=2)
    tol = float(np.clip(np.percentile(d[seed], 90) * 1.5, 18, 45))
    board_L = float(board.mean())
    # 板そのもの＋影で少し暗くなった板（無彩色のまま明るさだけ下がった所）
    bg = (d < tol) | ((chroma <= 12) & (L >= board_L * 0.68))
    if protect is not None:  # AIが商品（服・タグ）と確信している所は白くしない
        bg &= ~(np.asarray(protect.resize((w, h), Image.BILINEAR)) >= 200)
    lab, _ = ndimage.label(bg)
    ids = np.unique(lab[seed])
    bg = np.isin(lab, ids[ids > 0])
    # 点々を作らないように整える
    r = max(2, round(max(h, w) * 0.004))
    bg = _morph("open", bg, r)
    bg = _morph("close", bg, r)
    lab, k = ndimage.label(bg)
    if k:
        areas = ndimage.sum(bg, lab, index=np.arange(1, k + 1))
        bg = np.isin(lab, np.flatnonzero(areas >= h * w * 0.002) + 1)
    if not bg.any():
        return img
    a = Image.fromarray(bg.astype(np.uint8) * 255).resize(img.size, Image.BILINEAR)
    a = np.asarray(a.filter(ImageFilter.GaussianBlur(max(1.0, img.size[0] / w * 1.2)))).astype(np.float32)[..., None] / 255
    out = np.asarray(img, dtype=np.float32) * (1 - a) + 255 * a
    return Image.fromarray(out.clip(0, 255).astype(np.uint8))


def render_closeup(path: Path, args, rotation: int = 0, crop=None, whiten: bool = True,
                   raw: np.ndarray | None = None) -> Image.Image:
    """アップ写真：正方形に切り抜き（位置は crop）、白い板を白くして出力サイズにする"""
    img = rotate_img(load_image(path), rotation)
    box = crop_box(img.size, crop or default_crop())
    sq = img.crop(box)
    protect = None
    if raw is not None:
        protect = Image.fromarray(rotate_raw(raw, rotation)).resize(img.size, Image.BILINEAR).crop(box)
    if sq.size[0] > args.size * 1.5:
        sq = sq.resize((int(args.size * 1.5),) * 2, Image.LANCZOS)
    if whiten and not args.keep_bg:
        sq = paint_edge_board(sq, protect, getattr(args, "bg_color", "auto"))
    return sq.resize((args.size, args.size), Image.LANCZOS)


WHITE, BLACK = (255, 255, 255), (0, 0, 0)


def is_dark_background(img: Image.Image, mask: Image.Image | None) -> bool:
    """商品のまわりの背景が暗い（黒っぽいマットなど）か"""
    from scipy import ndimage
    small = img.resize(_fit(img.size, 400), Image.BILINEAR)
    arr = np.asarray(small, dtype=np.float32).mean(axis=2)
    if mask is not None:
        m = np.asarray(mask.resize(small.size, Image.BILINEAR)) > 127
        if m.any() and (~m).any():
            ring = ndimage.binary_dilation(m, iterations=max(3, int(0.06 * max(small.size)))) & ~m
            sel = arr[ring] if ring.any() else arr[~m]
            return float(np.median(sel)) < 110
    h, w = arr.shape
    b = max(2, int(min(h, w) * 0.05))
    border = np.concatenate([arr[:b].ravel(), arr[-b:].ravel(), arr[:, :b].ravel(), arr[:, -b:].ravel()])
    return float(np.median(border)) < 110


def background_color(args, img: Image.Image, mask: Image.Image | None) -> tuple:
    """出来上がりの背景色：自動（暗い背景なら黒）／白／黒"""
    mode = getattr(args, "bg_color", "auto")
    if mode == "black":
        return BLACK
    if mode == "white":
        return WHITE
    return BLACK if is_dark_background(img, mask) else WHITE


def slot_aspect(args, slots: int = 1) -> float:
    """出来上がりの中で1枚が占める枠の縦横比（ペアなら半分の幅）"""
    rw, rh = parse_ratio(args.ratio)
    out_w, out_h = args.size, args.size * rh / rw
    gap = min(out_w, out_h) * args.gap if slots > 1 else 0
    return ((out_w - gap * (slots - 1)) / slots) / out_h


def crop_around(img: Image.Image, box, aspect: float, margin: float, fill=(255, 255, 255)) -> Image.Image:
    """商品（box）が中央に来るように、背景ごと指定の縦横比で切り抜く。
    商品のまわりに margin の余白。写真の外にはみ出す分は白で埋める"""
    W, H = img.size
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    m = min(0.45, max(0.0, margin))
    need_w, need_h = bw / (1 - 2 * m), bh / (1 - 2 * m)
    if aspect is None:  # 商品の形そのまま（余白つき）
        aspect = need_w / need_h
    if need_w / need_h > aspect:
        rw = need_w; rh = rw / aspect
    else:
        rh = need_h; rw = rh * aspect
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    left, top = cx - rw / 2, cy - rh / 2
    # 写真の中に収まるなら、はみ出さないように寄せる（商品は少しずれても背景で埋まる方が自然）
    if rw <= W:
        left = min(max(0, left), W - rw)
    if rh <= H:
        top = min(max(0, top), H - rh)
    out = Image.new("RGB", (max(1, round(rw)), max(1, round(rh))), fill)
    out.paste(img, (round(-left), round(-top)))
    return out


def clean_crop_box(img: Image.Image, mask: Image.Image, box, margin: float):
    """商品のまわりに余白をとった枠。ただし余白に床・マットなど「撮影台と違う物」が入る方向は、
    入らなくなるところまで枠を内側に寄せる（正方形にはしない）"""
    from scipy import ndimage
    W, H = img.size
    k = min(1.0, 800 / max(W, H))
    sw, sh = max(1, int(W * k)), max(1, int(H * k))
    arr = ndimage.gaussian_filter(np.asarray(img.resize((sw, sh), Image.BILINEAR), dtype=np.float32), sigma=(1.5, 1.5, 0))
    prod = np.asarray(mask.resize((sw, sh), Image.BILINEAR)) > 100
    bx0, by0, bx1, by1 = [int(round(v * k)) for v in box]
    # 撮影台を見つける：商品のまわりから、くっきりした境目（台のふち等）を越えずに広がる範囲。
    # 光のムラ・影のような「なだらかな明るさの変化」は越えて広がるので、台の暗い側も台として扱える
    arr = ndimage.gaussian_filter(np.asarray(img.resize((sw, sh), Image.BILINEAR), dtype=np.float32), sigma=(2, 2, 0))
    g = np.zeros((sh, sw), np.float32)
    for ch in range(3):
        g = np.maximum(g, np.hypot(ndimage.sobel(arr[..., ch], 1), ndimage.sobel(arr[..., ch], 0)))
    passable = (g < 25) & ~prod
    seeds = ndimage.binary_dilation(prod, iterations=max(3, int(0.008 * max(sw, sh)))) & passable
    if seeds.sum() < 30:
        return box_with_margin(box, margin, W, H)
    lab, _ = ndimage.label(passable)
    ids = np.unique(lab[seeds])
    board = np.isin(lab, ids[ids > 0])
    # 台でも商品でもない所＝床・マットなど。商品の輪郭すぐそば（境目の線）は除く
    edge_band = ndimage.binary_dilation(prod, iterations=max(3, int(0.012 * max(sw, sh))))
    dirty = ~board & ~edge_band
    # 板のつなぎ目の線・影・小さな点は無視して、床やマットのような「広い面」だけを対象にする
    dirty = ndimage.binary_opening(dirty, structure=_disk(max(2, int(0.006 * max(sw, sh)))))
    lab, n = ndimage.label(dirty)
    if n:
        areas = ndimage.sum(dirty, lab, index=np.arange(1, n + 1))
        dirty = np.isin(lab, np.flatnonzero(areas >= sw * sh * 0.002) + 1)
    mx, my = int((bx1 - bx0) * margin), int((by1 - by0) * margin)
    x0, y0 = max(0, bx0 - mx), max(0, by0 - my)
    x1, y1 = min(sw, bx1 + mx), min(sh, by1 + my)
    for _ in range(3):  # 4方向を何度か見直す（縦と横の範囲が互いに影響するため）
        # 左：商品の左端から外へ見ていき、汚れた列の手前で止める
        for x in range(bx0 - 1, x0 - 1, -1):
            if dirty[y0:y1, x].mean() > 0.02:
                x0 = x + 1; break
        for x in range(bx1, x1):
            if dirty[y0:y1, x].mean() > 0.02:
                x1 = x; break
        for y in range(by0 - 1, y0 - 1, -1):
            if dirty[y, x0:x1].mean() > 0.02:
                y0 = y + 1; break
        for y in range(by1, y1):
            if dirty[y, x0:x1].mean() > 0.02:
                y1 = y; break
    return (int(x0 / k), int(y0 / k), int(min(W, x1 / k)), int(min(H, y1 / k)))


def box_with_margin(box, margin, W, H):
    x0, y0, x1, y1 = box
    mx, my = (x1 - x0) * margin, (y1 - y0) * margin
    return (int(max(0, x0 - mx)), int(max(0, y0 - my)), int(min(W, x1 + mx)), int(min(H, y1 + my)))


def extract_subject(path: Path, args, session, rotation: int = 0, raw: np.ndarray | None = None,
                    slots: int = 1):
    """商品部分だけを切り出す。(画像, マスク or None) を返す"""
    img = rotate_img(load_image(path), rotation)
    if raw is not None:
        raw = rotate_raw(raw, rotation)
    if args.keep_bg:
        # 背景は残す：商品の位置だけAIで調べて、商品が中心になるように切り抜く
        box = mask = None
        if session is not None:
            mask = make_mask(img, session, raw, refine=False)
            box = bbox_from_mask(mask)
        if box is None:
            box = (0, 0, img.width, img.height)
        if getattr(args, "fit", False):
            # 商品の形に合わせる：床・マットが写らないように切り抜く（正方形にしない）
            cb = clean_crop_box(img, mask, box, args.margin) if mask is not None else box
            out = img.crop(cb)
            out.info["bg"] = background_color(args, img, mask)
            return out, None
        # 1枚：出来上がりの形（正方形）いっぱいに。ペア：商品の形のまま切り抜いて、あとで白地（暗い背景なら黒地）に並べる
        bg = background_color(args, img, mask)
        out = crop_around(img, box, slot_aspect(args, slots) if slots == 1 else None, args.margin, bg)
        out.info["bg"] = bg
        return out, None
    mask = make_mask(img, session, raw, refine=not args.no_refine)
    box = bbox_from_mask(mask)
    if box is None:
        raise RuntimeError("商品を検出できませんでした")
    bg = background_color(args, img, mask)
    subject = Image.composite(img, Image.new("RGB", img.size, bg), mask).crop(box)
    subject.info["bg"] = bg
    return subject, mask.crop(box)


def compose(items, args) -> Image.Image:
    """切り出した商品（1つ or 複数）を白いキャンバスの中央に並べる"""
    rw, rh = parse_ratio(args.ratio)
    out_w = args.size
    out_h = round(args.size * rh / rw)
    if args.keep_bg and getattr(args, "fit", False):
        # 商品の形に合わせる：長い辺を出力サイズに。ペアは高さをそろえて横に並べる（間に白いすき間）
        if len(items) == 1:
            im = items[0][0]
            k = args.size / max(im.size)
            return im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.LANCZOS)
        h = args.size
        gap = round(h * args.gap)
        kb_bg = BLACK if any(im.info.get("bg") == BLACK for im, _ in items) else WHITE
        ims = [im.resize((max(1, round(im.width * h / im.height)), h), Image.LANCZOS) for im, _ in items]
        canvas = Image.new("RGB", (sum(i.width for i in ims) + gap * (len(ims) - 1), h), kb_bg)
        x = 0
        for i in ims:
            canvas.paste(i, (x, 0)); x += i.width + gap
        return canvas
    if args.keep_bg:
        # 背景を残す場合：切り抜いた写真をそのまま枠いっぱいに並べる（ペアの間だけ白いすき間）
        gap = round(min(out_w, out_h) * args.gap) if len(items) > 1 else 0
        sw = (out_w - gap * (len(items) - 1)) // len(items)
        kb_bg = BLACK if any(im.info.get("bg") == BLACK for im, _ in items) else WHITE
        canvas = Image.new("RGB", (out_w, out_h), kb_bg)
        if len(items) == 1:
            return items[0][0].resize((out_w, out_h), Image.LANCZOS)
        # ペア：同じ高さにそろえて、白地の中央に並べる
        pad = round(min(out_w, out_h) * args.margin * 0.5)
        h = min(out_h - 2 * pad, min((sw * im.height / im.width) for im, _ in items))
        h = int(min(h, out_h - 2 * pad))
        sizes = [(max(1, int(im.width * h / im.height)), h) for im, _ in items]
        total = sum(w for w, _ in sizes) + gap * (len(items) - 1)
        if total > out_w - 2 * pad:  # 幅が足りなければ全体を縮める
            k = (out_w - 2 * pad - gap * (len(items) - 1)) / sum(w for w, _ in sizes)
            sizes = [(max(1, int(w * k)), max(1, int(hh * k))) for w, hh in sizes]
            total = sum(w for w, _ in sizes) + gap * (len(items) - 1)
        x = (out_w - total) // 2
        for (im, _), (w, hh) in zip(items, sizes):
            canvas.paste(im.resize((w, hh), Image.LANCZOS), (x, (out_h - hh) // 2))
            x += w + gap
        return canvas
    pad = round(min(out_w, out_h) * args.margin)
    gap = round(min(out_w, out_h) * args.gap) if len(items) > 1 else 0
    avail_w, avail_h = out_w - pad * 2, out_h - pad * 2

    # 全アイテムを同じ倍率で縮小（表と裏の大きさがそろう）
    total_w = sum(im.width for im, _ in items)
    max_h = max(im.height for im, _ in items)
    scale = min((avail_w - gap * (len(items) - 1)) / total_w, avail_h / max_h)

    resized = []
    # 背景色：どれか1枚でも黒背景なら黒（ペアで色がそろうように）
    bg = BLACK if any(im.info.get("bg") == BLACK for im, _ in items) else WHITE
    for im, m in items:
        size = (max(1, round(im.width * scale)), max(1, round(im.height * scale)))
        resized.append((im.resize(size, Image.LANCZOS),
                        m.resize(size, Image.LANCZOS) if m is not None else None))

    group_w = sum(im.width for im, _ in resized) + gap * (len(resized) - 1)
    x = (out_w - group_w) // 2
    canvas = Image.new("RGB", (out_w, out_h), bg)

    positions = []
    for im, m in resized:
        y = (out_h - im.height) // 2
        positions.append((im, m, x, y))
        x += im.width + gap

    if args.shadow and bg == WHITE:  # 黒い背景では影は見えないので付けない
        shadow = Image.new("L", (out_w, out_h), 0)
        for im, m, px, py in positions:
            if m is not None:
                shadow.paste(m.point(lambda v: int(v * 0.22)), (px, py + round(out_h * 0.012)))
        shadow = shadow.filter(ImageFilter.GaussianBlur(out_w * 0.012))
        canvas = Image.composite(Image.new("RGB", (out_w, out_h), (0, 0, 0)), canvas, shadow)

    for im, m, px, py in positions:
        canvas.paste(im, (px, py), m) if m is not None else canvas.paste(im, (px, py))
    return canvas


def save(canvas: Image.Image, out_dir: Path, stem: str, args, overwrite: bool = True) -> Path:
    out_path = out_dir / (stem + ".jpg")
    n = 2
    while not overwrite and out_path.exists():
        out_path = out_dir / f"{stem}_{n}.jpg"
        n += 1
    canvas.save(out_path, "JPEG", quality=args.quality, optimize=True, subsampling=0)
    return out_path


PAIR_SUFFIXES = [("表", "裏"), ("front", "back"), ("f", "b"), ("おもて", "うら")]


def split_pair_name(stem: str):
    """'pants01_表' → ('pants01', 0) / 'pants01_裏' → ('pants01', 1) / 該当なし → None"""
    low = stem.lower()
    for front, back in PAIR_SUFFIXES:
        for idx, suf in enumerate((front, back)):
            for sep in ("_", "-", " ", ""):
                tail = sep + suf
                if low.endswith(tail) and len(stem) > len(tail):
                    # 'f'/'b' は区切り文字ありのときだけ認識（誤判定防止）
                    if len(suf) == 1 and sep == "":
                        continue
                    return stem[: -len(tail)], idx
    return None


def make_groups(files, pair: bool):
    """処理単位（1枚 or 2枚）のリストと出力名を返す"""
    if not pair:
        return [([f], f.stem) for f in files]

    named, rest = {}, []
    for f in files:
        r = split_pair_name(f.stem)
        if r:
            named.setdefault(r[0], [None, None])[r[1]] = f
        else:
            rest.append(f)

    groups = []
    for base, (front, back) in named.items():
        if front and back:
            groups.append(([front, back], base))
        else:  # 片方しかない場合は名前順ペアの候補に回す
            rest.append(front or back)
    rest.sort()
    for i in range(0, len(rest) - 1, 2):
        a, b = rest[i], rest[i + 1]
        groups.append(([a, b], f"{a.stem}+{b.stem}"))
    if len(rest) % 2 == 1:
        groups.append(([rest[-1]], rest[-1].stem))
    groups.sort(key=lambda g: g[1])
    return groups


def main():
    p = argparse.ArgumentParser(description="出品写真の背景を白にして、正方形に整えます")
    p.add_argument("input", help="写真が入っているフォルダ（または1枚の画像）")
    p.add_argument("output", help="保存先フォルダ")
    p.add_argument("--size", type=int, default=1200, help="出力の横幅px（デフォルト1200）")
    p.add_argument("--ratio", default="1:1", help="縦横比 横:縦（デフォルト 1:1）")
    p.add_argument("--margin", type=float, default=0.06, help="余白の割合（デフォルト0.06）")
    p.add_argument("--quality", type=int, default=92, help="JPEG画質（デフォルト92）")
    p.add_argument("--keep-bg", action="store_true", help="背景を消さない")
    p.add_argument("--bg-color", choices=["auto", "white", "black"], default="auto",
                   help="背景の色：auto（暗い背景なら黒）/ white / black")
    p.add_argument("--fit", action="store_true", help="背景を消さないとき、正方形にせず商品の形に合わせて切り抜く（床・マットを写さない）")
    p.add_argument("--shadow", action="store_true", help="うっすら影をつける")
    p.add_argument("--pair", action="store_true", help="表・裏の2枚を横に並べて1枚にまとめる")
    p.add_argument("--gap", type=float, default=0.04, help="--pair 時の間隔の割合（デフォルト0.04）")
    p.add_argument("--no-refine", action="store_true", help="すき間の背景除去を行わない")
    p.add_argument("--model", default="isnet-general-use",
                   help="切り抜きモデル: isnet-general-use（標準）/ u2net / birefnet-general（高精度・重い）")
    args = p.parse_args()

    src = Path(args.input)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    files = [src] if src.is_file() else sorted(
        f for f in src.iterdir() if f.suffix.lower() in EXTS and not f.name.startswith(".")
    )
    if not files:
        sys.exit("画像が見つかりませんでした")

    print(f"切り抜きモデルを準備中: {args.model}（初回はダウンロードに少し時間がかかります）")
    session = new_session(args.model)

    groups = make_groups(files, args.pair)
    ok, ng = 0, []
    for i, (group, stem) in enumerate(groups, 1):
        names = " + ".join(f.name for f in group)
        try:
            items = [extract_subject(f, args, session, slots=len(group)) for f in group]
            out = save(compose(items, args), out_dir, stem, args)
            ok += 1
            print(f"[{i}/{len(groups)}] OK  {names} -> {out.name}")
        except Exception as e:
            ng.append((names, str(e)))
            print(f"[{i}/{len(groups)}] NG  {names}: {e}")

    print(f"\n完了: {ok}枚 成功 / {len(ng)}枚 失敗  保存先: {out_dir}")
    for name, err in ng:
        print(f"  - {name}: {err}")


if __name__ == "__main__":
    main()
