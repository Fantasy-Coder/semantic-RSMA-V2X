@echo off
rem 由 OpenCode 于 2026-12-18 创建，可删除本文件完全无副作用
rem 作用：临时把 origin 切到 HTTPS（经 Clash 7897）备份推送
cd /d "D:\四个系统文件\桌面\毕业设计\中期答辩\code"
git remote set-url origin https://github.com/Fantasy-Coder/semantic-RSMA-V2X.git
git push origin main
