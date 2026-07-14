#!/usr/bin/python
# -*- coding:utf-8 -*-
import os
import io
import gzip
import json
import mmap
import time
import hashlib
from typing import Optional, Tuple, List, Dict

import numpy as np
import torch
from collections import OrderedDict


# -------------------- gzip(json) 编解码 --------------------
def _compress_json_str(s: str) -> bytes:
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode='wb', compresslevel=6) as f:
        f.write(s.encode('utf-8'))
    return buf.getvalue()

def _decompress_json_bytes(b: bytes) -> Dict:
    buf = io.BytesIO(b)
    with gzip.GzipFile(fileobj=buf, mode='rb') as f:
        return json.loads(f.read().decode('utf-8'))


def compress(obj) -> bytes:
    return _compress_json_str(json.dumps(obj, ensure_ascii=False))


def create_mmap(iterator, out_dir: str, total_len: Optional[int] = None, commit_batch: int = 10000, abbr_desc_len: int = 50):
    os.makedirs(out_dir, exist_ok=True)
    data_path = os.path.join(out_dir, "data.bin")
    index_path = os.path.join(out_dir, "index.txt")

    written = 0
    with open(data_path, "wb") as data_file, open(index_path, "w", encoding="utf-8") as index_file:
        for item in iterator:
            if item is None:
                continue
            _id, data, properties = item[:3]

            start = data_file.tell()
            data_file.write(compress(data))
            end = data_file.tell()
            index_file.write(f"{_id}\t{start}\t{end}\t{json.dumps(properties, ensure_ascii=False)}\n")

            written += 1
            if commit_batch and written % commit_batch == 0:
                data_file.flush()
                index_file.flush()
                desc = f"{written}"
                if total_len is not None:
                    desc += f"/{total_len}"
                print(f"[create_mmap] processed {desc} records")

    desc = f"{written}"
    if total_len is not None:
        desc += f"/{total_len}"
    print(f"[create_mmap] finished {desc} records -> {out_dir}")


# -------------------- LRU 缓存（props 用） --------------------
class _LRU:
    def __init__(self, cap: int = 1024):
        self.cap = cap
        self._d = OrderedDict()
    def get(self, k):
        if k in self._d:
            v = self._d.pop(k); self._d[k] = v; return v
        return None
    def put(self, k, v):
        if k in self._d: self._d.pop(k)
        self._d[k] = v
        if len(self._d) > self.cap:
            self._d.popitem(last=False)


# -------------------- 兼容视图 --------------------
class _IndexesView:
    def __init__(self, ds: "MMAPDataset"): self.ds = ds
    def __len__(self): return len(self.ds)
    def __getitem__(self, i: int) -> Tuple[str, int, int]:
        s, e = self.ds._offsets[i]
        return (self.ds.id_at(i), int(s), int(e))

class _PropsView:
    def __init__(self, ds: "MMAPDataset", cap: int = 1024):
        self.ds = ds
        self._cache = _LRU(cap)
    def __len__(self): return len(self.ds)
    def __getitem__(self, i: int) -> Dict:
        v = self._cache.get(i)
        if v is not None: return v
        off, ln = self.ds._props_offsets[i]
        obj = _decompress_json_bytes(self.ds._props_mmap[int(off): int(off)+int(ln)])
        self._cache.put(i, obj)
        return obj


# ============================================================
# 主类：基于 split 索引“就地生成并使用”小三件套
# 支持两种 split 格式：
#   1) 4 列：id \t start \t end \t props_json     —— 直接用，最快
#   2) 1 列：id                                   —— 将用同目录 index.txt 补齐
# 依赖 data.bin（cpsea.py 已生成）
# ============================================================
class MMAPDataset(torch.utils.data.Dataset):
    def __init__(self, mmap_dir: str, specify_data: Optional[str] = None, specify_index: Optional[str] = None) -> None:
        super().__init__()
        self.mmap_dir = os.path.abspath(mmap_dir)

        # data.bin
        self._data_path = specify_data or os.path.join(self.mmap_dir, "data.bin")
        if not os.path.exists(self._data_path):
            raise FileNotFoundError(f"[MMAPDataset] data.bin 不存在: {self._data_path}")

        # split 索引（默认用 index.txt）
        self._legacy_index_path = specify_index or os.path.join(self.mmap_dir, "index.txt")
        if not os.path.exists(self._legacy_index_path):
            raise FileNotFoundError(f"[MMAPDataset] 索引不存在: {self._legacy_index_path}")

        # 按文件名+mtime 生成稳定前缀
        self._prefix = self._derive_prefix(self._legacy_index_path)

        # split 小三件套路径
        self._off_path   = os.path.join(self.mmap_dir, f"offsets.{self._prefix}.npy")
        self._idoff_path = os.path.join(self.mmap_dir, f"id_offsets.{self._prefix}.npy")
        self._ids_path   = os.path.join(self.mmap_dir, f"ids.{self._prefix}.bin")
        self._poff_path  = os.path.join(self.mmap_dir, f"props_offsets.{self._prefix}.npy")
        self._props_path = os.path.join(self.mmap_dir, f"props.{self._prefix}.bin")

        # 缺就建
        if not all(os.path.exists(p) for p in [self._off_path, self._idoff_path, self._ids_path, self._poff_path, self._props_path]):
            self._build_split_from_legacy(self._legacy_index_path)

        # 运行期资源（子进程不带）
        self._data_file = None;  self._data_mmap = None
        self._ids_file  = None;  self._ids_mmap  = None
        self._props_file= None;  self._props_mmap= None
        self._offsets = None
        self._id_offsets = None
        self._props_offsets = None
        self._length = None

        self._open_files()

        # 兼容旧代码
        self._indexes = _IndexesView(self)
        self._properties = _PropsView(self)

    # ---------- 多进程友好 ----------
    def __getstate__(self):
        st = self.__dict__.copy()
        for k in ("_data_file","_data_mmap","_ids_file","_ids_mmap","_props_file","_props_mmap",
                  "_offsets","_id_offsets","_props_offsets"):
            st[k] = None
        return st

    def __setstate__(self, st):
        self.__dict__.update(st)
        self._open_files()
        self._indexes = _IndexesView(self)
        self._properties = _PropsView(self)

    # ---------- 打开/关闭 ----------
    def _open_files(self):
        # data.bin
        if self._data_file is None:
            self._data_file = open(self._data_path, "rb")
        if self._data_mmap is None:
            self._data_mmap = mmap.mmap(self._data_file.fileno(), 0, access=mmap.ACCESS_READ)

        # ids
        if self._ids_file is None:
            self._ids_file = open(self._ids_path, "rb")
        if self._ids_mmap is None:
            self._ids_mmap = mmap.mmap(self._ids_file.fileno(), 0, access=mmap.ACCESS_READ)

        # props
        if self._props_file is None:
            self._props_file = open(self._props_path, "rb")
        if self._props_mmap is None:
            self._props_mmap = mmap.mmap(self._props_file.fileno(), 0, access=mmap.ACCESS_READ)

        # numpy 视图
        if self._offsets is None:
            self._offsets = np.load(self._off_path, mmap_mode="r")               # (N,2) 
        if self._id_offsets is None:
            self._id_offsets = np.load(self._idoff_path, mmap_mode="r")          # (N,)
        if self._props_offsets is None:
            self._props_offsets = np.load(self._poff_path, mmap_mode="r")        # (N,)

        self._length = int(self._offsets.shape[0])

    def __del__(self):
        for mm in ("_data_mmap","_ids_mmap","_props_mmap"):
            try:
                obj = getattr(self, mm, None)
                if obj is not None: obj.close()
            except Exception: pass
        for fp in ("_data_file","_ids_file","_props_file"):
            try:
                obj = getattr(self, fp, None)
                if obj is not None: obj.close()
            except Exception: pass

    # ---------- Dataset 接口 ----------
    def __len__(self): return self._length

    def __getitem__(self, idx: int):
        if idx < 0 or idx >= self._length: raise IndexError(idx)
        s, e = self._offsets[idx]
        retrieved_info = _decompress_json_bytes(self._data_mmap[int(s): int(e)])
        return retrieved_info

    # ---------- 公共方法：返回样本 ID ----------
    def id_at(self, idx: int) -> str:
        off, ln = self._id_offsets[idx]
        id_found = self._ids_mmap[int(off): int(off)+int(ln)].decode('utf-8')
        return id_found

    # ---------- 构建 ----------
    @staticmethod
    def _derive_prefix(path: str) -> str:
        base = os.path.basename(path)
        try:
            st = os.stat(path); sig = f"{st.st_size}-{int(st.st_mtime)}"
        except Exception:
            sig = str(time.time())
        md5 = hashlib.md5(sig.encode('utf-8')).hexdigest()[:8]
        stem = os.path.splitext(base)[0]
        return f"{stem}.{md5}"

    def _build_split_from_legacy(self, index_path: str):
        print(f"[MMAPDataset] 构建 split 小三件套: {os.path.basename(index_path)} -> {self._prefix}")

        lock_path = self._off_path + ".lock"
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.close(fd)
        except FileExistsError:
            # 另一个进程在建；最多等 600 秒
            for _ in range(6000):
                if all(os.path.exists(p) for p in [self._off_path, self._idoff_path, self._ids_path, self._poff_path, self._props_path]):
                    return
                time.sleep(0.1)

        try:
            ids_out   = open(self._ids_path, "wb")
            props_out = open(self._props_path, "wb")
            id_meta: List[Tuple[int,int]] = []
            props_meta: List[Tuple[int,int]] = []
            off_list: List[Tuple[int,int]] = []

            # 判断 split 是否只有 id 一列
            with open(index_path, 'r', encoding='utf-8') as f:
                first = f.readline()
                if not first: raise ValueError(f"{index_path} 是空文件")
                is_id_only = (len(first.rstrip('\n').split('\t')) == 1)

            if is_id_only:
                # 收集目标 id
                tgt = set()
                with open(index_path, 'r', encoding='utf-8') as f:
                    for ln in f:
                        sid = ln.strip()
                        if sid: tgt.add(sid)
                full = os.path.join(self.mmap_dir, "index.txt")
                if not os.path.exists(full):
                    raise FileNotFoundError("split 只有 id，但未找到同目录 index.txt 以补齐 start/end/props")
                with open(full, 'r', encoding='utf-8') as f:
                    for ln in f:
                        parts = ln.rstrip('\n').split('\t',3)
                        if len(parts) < 4: continue
                        _id, s, e, pj = parts[0], parts[1], parts[2], parts[3]
                        if _id in tgt:
                            s, e = int(s), int(e)
                            off_list.append((s, e))
                            # ids
                            p = ids_out.tell(); b = _id.encode('utf-8'); ids_out.write(b); id_meta.append((p, len(b)))
                            # props
                            p2 = props_out.tell(); pb = _compress_json_str(pj); props_out.write(pb); props_meta.append((p2, len(pb)))
            else:
                # 4 列直读
                with open(index_path, 'r', encoding='utf-8') as f:
                    for ln in f:
                        parts = ln.rstrip('\n').split('\t')
                        if len(parts) < 4: continue
                        _id, s, e = parts[0], parts[1], parts[2]
                        pj = '\t'.join(parts[3:])
                        start, end = int(s), int(e)
                        off_list.append((start, end))
                        # ids
                        p = ids_out.tell(); b = _id.encode('utf-8'); ids_out.write(b); id_meta.append((p, len(b)))
                        # props
                        p2 = props_out.tell(); pb = _compress_json_str(pj); props_out.write(pb); props_meta.append((p2, len(pb)))

            ids_out.close(); props_out.close()

            off_arr  = np.asarray(off_list, dtype=np.int64).reshape(-1,2)
            id_arr   = np.asarray(id_meta,  dtype=[('off','<u8'),('len','<u4')])
            poff_arr = np.asarray(props_meta, dtype=[('off','<u8'),('len','<u4')])

            np.save(self._off_path,  off_arr)
            np.save(self._idoff_path, id_arr)
            np.save(self._poff_path,  poff_arr)

            print(f"[MMAPDataset] 已生成：{self._prefix}  N={off_arr.shape[0]}")
            print(f"  {os.path.basename(self._off_path)}           shape={off_arr.shape}, dtype={off_arr.dtype}")
            print(f"  {os.path.basename(self._idoff_path)}         shape={id_arr.shape},  dtype={id_arr.dtype}")
            print(f"  {os.path.basename(self._poff_path)}          shape={poff_arr.shape}, dtype={poff_arr.dtype}")

        finally:
            try: os.remove(lock_path)
            except Exception: pass
