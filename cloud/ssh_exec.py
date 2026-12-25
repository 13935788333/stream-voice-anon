#!/usr/bin/env python
"""AutoDL 远程执行工具：通过 SSH 在云端实例上执行命令并打印结果。

用法:
  python ssh_exec.py <host> <port> <password> <command...>

首次会写 host key 到本地 known_hosts（AutoAddPolicy）。
"""
import sys
import paramiko

def main():
    if len(sys.argv) < 5:
        print("用法: python ssh_exec.py <host> <port> <password> <command...>", file=sys.stderr)
        sys.exit(2)
    host = sys.argv[1]
    port = int(sys.argv[2])
    pwd = sys.argv[3]
    cmd = sys.argv[4]
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(host, port=port, username="root", password=pwd, timeout=30)
    stdin, stdout, stderr = client.exec_command(cmd, timeout=3600, get_pty=True)
    out = stdout.read().decode(errors="replace")
    err = stderr.read().decode(errors="replace")
    if out:
        print(out)
    if err:
        print(err, file=sys.stderr)
    code = stdout.channel.recv_exit_status()
    client.close()
    sys.exit(code)

if __name__ == "__main__":
    main()
