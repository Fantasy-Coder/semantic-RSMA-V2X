Git 推送配置（OpenCode 于 2026-12-18 添加，均可删除）
======================================================

1) SSH 保活：C:\Users\99721\.ssh\config
   创建时该文件不存在（无 .bak_opencode 备份）。
   删除：del "C:\Users\99721\.ssh\config"   ——删后不影响推送，只是少了 30s 保活。
   内容只写了 github.com / ssh.github.com 走 443。

2) 远端地址：仍是 SSH over 443
   ssh://git@ssh.github.com:443/Fantasy-Coder/semantic-RSMA-V2X.git
   这本来就在仓库 .git/config 里，不属于本次新增。

3) HTTPS 备份推送脚本：code\tools\push_backup.bat
   作用：把 origin 临时切成 https://github.com/... 再 push，
   需要 C:\Users\99721\.gitconfig 里的 http.proxy=127.0.0.1:7897（原有，不是本次添加）。
   推完后如需恢复：git remote set-url origin ssh://git@ssh.github.com:443/Fantasy-Coder/semantic-RSMA-V2X.git
   （也可以不恢复，下次 push 若失败再切回即可）

4) 未写入任何系统环境变量、未改 PATH、未在 C 盘装任何软件。
   本仓库换新电脑时直接删掉 tools\push_backup.bat 即可。
