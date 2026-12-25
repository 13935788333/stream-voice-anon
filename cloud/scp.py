#!/usr/bin/env python
"""AutoDL 文件传输工具：上传/下载文件。

用法:
  python scp.py upload <host> <port> <password> <local> <remote>
  python scp.py download <host> <port> <password> <remote> <local>
"""
import sys
import os
import paramiko

def main():
    if len(sys.argv) < 7:
        print("用法: python scp.py <upload|download> <host> <port> <password> <local> <remote>", file=sys.stderr)
        sys.exit(2)
    op = sys.argv[1]
    host = sys.argv[2]
    port = int(sys.argv[3])
    pwd = sys.argv[4]
    src = sys.argv[5]
    dst = sys.argv[6]

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(host, port=port, username="root", password=pwd, timeout=30)
    sftp = client.open_sftp()
    if op == "upload":
        # upload <local> <remote>
        sftp.put(src, dst)
        print("UPLOADED", src, "->", dst)
    elif op == "download":
        # download <remote> <local>
        sftp.get(src, dst)
        print("DOWNLOADED", src, "->", dst)
    else:
        print("未知操作:", op, file=sys.stderr)
        sys.exit(2)
    sftp.close()
    client.close()

if __name__ == "__main__":
    main()
