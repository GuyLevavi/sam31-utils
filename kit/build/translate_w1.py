#!/usr/bin/env python3
"""Translate VideoSegLabeling's Chinese UI/API strings to English.

Usage: python3 translate_w1.py <w1 source dir>
Runs after patch_w1.py, before the frontend build. Fails if any Chinese text is left untranslated.
"""
import re, sys
from pathlib import Path

CJK = r'[　-〿一-鿿＀-￯]'
SEG = re.compile(CJK + r'(?:[^"\'`<>{}\n]*' + CJK + r')?')

# Whole-phrase fixes where word order differs (applied first, literally).
PRE = {
    '重置 ${target.username} 的密码': 'Reset password: ${target.username}',
    '${target.username} 的密码已重置，该账户需要重新登录。': 'Password reset for ${target.username}; they must log in again.',
    '`转移 ${row.name} 的所属账户`': '`Change owner of ${row.name}`',
    '>GPU 管理<': '>GPU<',
    '共 {total} 个项目': '{total} projects',
    '共 {users.length} 个账户': '{users.length} accounts',
    '`，当前显示 ${rows.length} 个`': '`, showing ${rows.length}`',
    '`将“${row.name}”移入回收站？视频和标注文件会保留，可在回收站恢复。`':
        '`Move “${row.name}” to the trash? Videos and annotations are kept and can be restored from the trash.`',
    '视频 {index + 1}/{len(videos)}：打包 mask': 'video {index + 1}/{len(videos)}: packing mask',
}

T = {
 '账户': 'Account', '取消': 'Cancel', '项目不存在': 'Project not found', '返回标注': 'Back to labeling',
 '视频': 'Video', '状态': 'Status', '清空搜索': 'Clear search', '操作': 'Actions', '导出失败': 'Export failed',
 '处理中': 'Working', '刷新': 'Refresh', '项目管理': 'Projects', '项目名称': 'Project name',
 '项目仍有导出任务，请等待导出结束后再彻底删除': 'Project still has export jobs; wait for them to finish before deleting permanently',
 '需要管理员权限': 'Admin rights required', '重命名': 'Rename', '释放': 'Release', '转移': 'Transfer',
 '账户管理': 'Accounts', '账户不存在': 'Account not found', '读取标注': 'Reading annotations',
 '系统已经初始化': 'System is already initialized', '管理员': 'Admin', '管理': 'Manage', '空闲': 'Idle',
 '目标账户不存在或已停用': 'Target account does not exist or is disabled', '的所属账户': 'owner', '用户名': 'Username',
 '模拟模式（不占用 GPU）': 'Mock mode (no GPU)', '服务正在停止': 'Server is shutting down',
 '搜索项目名称': 'Search project name', '搜索账户名称': 'Search account name', '所属账户': 'Owner',
 '彻底删除': 'Delete permanently', '已由管理员释放': 'Released by admin', '已启用': 'Active', '已停用': 'Disabled',
 '多目标视频': 'multi-object video', '只有管理员可以转移项目': 'Only admins can transfer projects',
 '取消重命名': 'Cancel rename', '共': 'Total', '全部账户': 'All accounts', '保存名称': 'Save name',
 '任务已中断': 'Job interrupted', '个项目': 'projects', '下一页': 'Next', '上一页': 'Previous',
 '首次创建的管理员将接管现有项目。其他账户由管理员创建，各自仅可访问自己的项目。':
    'The first admin created takes over existing projects. The admin creates other accounts; each sees only its own projects.',
 '项目路径不安全，不能删除公共目录或符号链接': 'Unsafe project path: will not delete a shared directory or symlink',
 '项目目录与其他项目重叠，不能彻底删除': 'Project directory overlaps another project; cannot delete permanently',
 '项目目录不存在': 'Project directory not found', '项目正在推理，请停止任务后再操作': 'Project is running inference; stop the job first',
 '项目文件不存在': 'Project file not found', '项目归属已更新': 'Project owner updated', '项目已重命名': 'Project renamed',
 '项目已移入回收站': 'Project moved to trash', '项目已恢复': 'Project restored', '项目已在回收站中': 'Project is already in the trash',
 '项目已创建': 'Project created', '项目名称不能为空': 'Project name cannot be empty',
 '项目及其文件已彻底删除': 'Project and its files permanently deleted', '项目列表类型': 'Project list type',
 '项目列表加载失败': 'Failed to load project list', '项目仍在推理，请先停止任务。': 'Project is still running inference; stop the job first.',
 '项目 JSON 已打包': 'Project JSON packed', '项目': 'Project', '重置并重新登录': 'Reset and log in again',
 '重置密码': 'Reset password', '重置后该账户需重新登录，项目、标注和 SAM session 保留。':
    'After the reset the account must log in again; projects, annotations and SAM session are kept.',
 '重置': 'Reset', '释放中': 'Releasing', '配置格式不正确，请检查数值范围及显卡列表。': 'Invalid settings: check the number ranges and GPU list.',
 '配置显卡分配与自动释放，查看各账户正在使用的资源。': 'Configure GPU allocation and auto-release; see what each account is using.',
 '配置已保存，重启后仍保留。分配规则用于新 session，空闲释放时间也应用于现有 session。':
    'Settings saved (kept across restarts). Allocation rules apply to new sessions; the idle-release time also applies to existing ones.',
 '配置保存失败，请检查存储目录权限。': 'Failed to save settings: check storage directory permissions.',
 '配置仍可保存。': 'Settings can still be saved.', '退出登录': 'Log out', '进度查询失败：': 'Progress query failed: ',
 '输入项目名称确认': 'Type the project name to confirm', '账户名称': 'Account name', '读取项目': 'Reading project',
 '请输入项目名称': 'Enter a project name', '请先登录': 'Please log in first',
 '请先恢复项目目录和 project.json，再刷新并恢复项目': 'Restore the project directory and project.json first, then refresh and restore the project',
 '请先停止当前传播，再释放 GPU。': 'Stop the current propagation before releasing the GPU.',
 '请使用受保护的项目': 'Use the protected project', '该账户已有同名项目，请先修改名称': 'This account already has a project with that name; rename it first',
 '设备': 'Device', '角色': 'Role', '视频不存在': 'Video not found', '（至少 6 位）': ' (at least 6 characters)',
 '自定义项目目录包含其他文件，无法安全彻底删除': 'Custom project directory contains other files; cannot delete it safely',
 '自定义存储路径需要管理员权限': 'Custom storage path requires admin rights', '自动分配': 'Auto-assign', '编码': 'Encoding',
 '统计 mask 文件': 'Counting mask files', '约每 10 秒刷新。其他程序占用的显卡不会被本系统强制释放。':
    'Refreshes about every 10 s. GPUs used by other programs are never force-released.',
 '等待导出': 'Waiting to export', '空闲自动释放（分钟）': 'Auto-release when idle (minutes)', '空闲 / 总显存': 'Free / total VRAM',
 '移入回收站？视频和标注文件会保留，可在回收站恢复。': ' to the trash? Videos and annotations are kept and can be restored from the trash.',
 '移入回收站': 'Move to trash', '确认重置': 'Confirm reset', '确认转移账户': 'Confirm owner change', '确认转移': 'Confirm transfer',
 '确认新密码': 'Confirm new password', '确认彻底删除': 'Confirm permanent delete', '确认密码': 'Confirm password',
 '确认名称与项目名称不一致': 'Confirmation does not match the project name', '确认修改并重新登录': 'Change and log in again',
 '目录中的项目编号不匹配，已拒绝删除': 'Project ID in the directory does not match; delete refused',
 '的密码已重置，该账户需要重新登录。': ' password reset; the account must log in again.', '的密码': 'password',
 '登录视频标注平台': 'Log in to video labeling', '登录': 'Log in', '留空允许全部；例如': 'Empty = all; e.g.',
 '用户名或密码错误，或账户已停用': 'Wrong username or password, or the account is disabled', '用户名已存在': 'Username already exists',
 '生成项目': 'Building project', '生成': 'Building', '点击重命名项目': 'Click to rename project',
 '点击转移所属账户': 'Click to change owner', '没有符合条件的账户': 'No matching accounts',
 '池自动分配设备，请通过 SAM_GPU_DEVICES 配置可用显卡。': ' pool assigns devices automatically; set allowed GPUs with SAM_GPU_DEVICES.',
 '每个账户最多一个 session，每张显卡最多一个推理进程。': 'At most one session per account and one inference process per GPU.',
 '此 session 正在推理，请等待或停止传播。': 'This session is running inference; wait or stop propagation.',
 '此 session 正在加载或推理；如需中止，请使用强制释放。': 'This session is loading or running inference; use Force release to abort.',
 '正常项目': 'Active projects', '正常': 'OK', '正在连接': 'Connecting', '正在读取配置': 'Loading settings',
 '正在提交后台任务': 'Submitting background job', '正在加载项目': 'Loading projects', '正在加载账户': 'Loading accounts',
 '正在加载': 'Loading', '正在删除': 'Deleting', '正在修改': 'Saving', '正在传播：': 'Propagating: ', '模拟模式': 'Mock mode',
 '模型正在推理，请稍后保存配置。': 'Model is running inference; save settings later.',
 '查看和管理自己的视频标注项目。': 'View and manage your video labeling projects.',
 '查看和管理各账户的项目，或调整项目归属。': 'View and manage every account’s projects, or change owners.',
 '未启动': 'Not started', '未允许': 'Not allowed', '最低空闲显存（MiB）': 'Min free VRAM (MiB)', '更新时间': 'Updated',
 '暂无项目，点击新建项目开始。': 'No projects yet. Click New project to start.',
 '暂无空闲 GPU，请稍后重试或释放自己的 session；不会抢占其他用户的任务。':
    'No free GPU. Retry later or release your own session; other users’ jobs are never pre-empted.',
 '暂无 session，未加载任何 GPU 池模型。': 'No sessions; no GPU-pool model loaded.',
 '普通账户仅能访问自己的项目，用户名支持字母、数字、下划线、点和连字符。':
    'Regular accounts only see their own projects. Usernames: letters, digits, underscore, dot, hyphen.',
 '普通账户': 'User', '显卡状态': 'GPU status', '显卡列表只能包含物理编号或 GPU UUID，以逗号分隔': 'GPU list may only contain physical indices or GPU UUIDs, comma-separated',
 '旧模式已在主进程加载模型，请先重启后端，再切换 GPU 池模式。': 'Legacy mode already loaded the model in the main process; restart the backend before switching to GPU-pool mode.',
 '无法连接服务器，请刷新重试': 'Cannot reach the server; refresh and retry',
 '无法确认目录归属：project.json 缺失，请先恢复该文件': 'Cannot verify directory ownership: project.json is missing; restore it first',
 '无法确认目录归属：project.json 损坏': 'Cannot verify directory ownership: project.json is corrupt',
 '无法可靠查询 GPU 空闲状态，请检查 nvidia-smi 和驱动。': 'Cannot reliably query GPU status; check nvidia-smi and the driver.',
 '新建项目': 'New project', '新建账户': 'New account', '新建普通账户': 'New user account', '新密码（至少 6 位）': 'New password (at least 6 characters)',
 '新密码': 'New password', '（文件缺失）': ' (files missing)', '文件缺失': 'Files missing', '数据状态': 'Data status',
 '操作失败，请重试。': 'Action failed, please retry.', '操作失败，请重试': 'Action failed, please retry',
 '操作失败，请检查输入（用户名仅限字母、数字、_.-，密码至少 6 位）': 'Action failed: check input (username: letters, digits, _.-; password at least 6 characters)',
 '操作失败，请检查输入后重试。': 'Action failed: check input and retry.', '搜索我的项目': 'Search my projects',
 '推理进程已退出，请重新启动 session。': 'Inference process exited; start the session again.',
 '推理进程响应超时（秒）': 'Inference process timeout (s)', '推理进程响应超时，已释放 session，请重新启动。': 'Inference process timed out; session released, start it again.',
 '推理模型': 'Model', '推理中': 'Inferring', '按需 GPU 池': 'On-demand GPU pool', '打开标注': 'Open labeling',
 '：打包': ': packing', '打包': 'Packing', '恢复项目': 'Restore project',
 '当前账户正在推理，请先停止任务再启动其他视频。': 'This account is already running inference; stop it before starting another video.',
 '当前账户': 'Current account', '，当前显示': ', showing', '当前密码不正确，请重新输入': 'Current password is wrong; try again',
 '当前密码': 'Current password', '强制释放': 'Force release', '已释放，请点击 Start Session 重新申请 GPU。': ' released; click Start Session to get a GPU again.',
 '已释放，请刷新列表。': ' released; refresh the list.', '已释放或不属于此项目，请重新启动 session。': ' released or not part of this project; start the session again.',
 '已释放或不属于此视频，请重新启动 session。': ' released or not part of this video; start the session again.',
 '已释放，已保存的标注保留。': ' released; saved annotations are kept.', '已用显存': 'Used VRAM', '已打包': 'packed',
 '已恢复当前视频的': 'Restored this video’s', '已存在同名项目，请修改项目名称': 'A project with that name exists; choose another name',
 '已启用。': ' enabled.', '已创建。': ' created.', '已分配': 'Assigned',
 '已关闭，GPU 已释放；已保存的标注保留。': ' closed, GPU released; saved annotations are kept.',
 '已停用，旧登录已失效。': ' disabled; old logins revoked.', '（已停用）': ' (disabled)',
 '已保存的标注保留，继续吗？': 'Saved annotations are kept. Continue?',
 '将永久删除项目的视频、标注、导出文件和索引，此操作无法恢复。目录已不存在时，仅清理残留索引。':
    'Permanently deletes the project’s videos, annotations, exports and index. This cannot be undone. If the directory is already gone, only the leftover index is cleaned.',
 '将关闭推理 session 并释放显卡。': 'Closes the inference session and releases the GPU. ',
 '将中止正在加载或运行的推理，尚未保存的结果会丢失。': 'Aborts loading or running inference; unsaved results are lost. ',
 '将': 'Move', '导出进度': 'Export progress', '导出完成': 'Export done', '导出子进程异常退出，请重试': 'Export subprocess crashed; please retry',
 '导出失败，请重试': 'Export failed, please retry', '导出处理中': 'Exporting', '密码（至少 6 位）': 'Password (at least 6 characters)',
 '密码': 'Password', '完成归档': 'Finishing archive', '复用已有导出': 'Reusing existing export', '处理视频': 'Processing video',
 '填写下方物理编号或完整 GPU UUID，以逗号分隔。': 'Physical indices (below) or full GPU UUIDs, comma-separated.',
 '回收站为空': 'Trash is empty', '回收站中的项目保留视频、标注和导出文件，恢复后可继续标注。':
    'Projects in the trash keep their videos, annotations and exports; restore to keep labeling.',
 '回收站': 'Trash', '启用多用户独立推理进程': 'Separate inference process per user', '启用': 'Enable',
 '后端未连接': 'Backend not connected', '后端已重启，请重新导出': 'Backend restarted; export again', '后端已停止，请重新导出': 'Backend stopped; export again',
 '合并': 'Merging', '可分配': 'Available', '只能管理自己的项目': 'You can only manage your own projects',
 '只有回收站中的项目才能彻底删除': 'Only projects in the trash can be deleted permanently', '取消转移账户': 'Cancel owner change',
 '取消转移': 'Cancel transfer', '压缩标注': 'Compressing annotations', '加载中': 'Loading', '利用率': 'Utilization',
 '删除项目文件失败，项目记录已保留；请检查目录权限后重试': 'Failed to delete project files (record kept); check directory permissions and retry',
 '初始化管理员账户': 'Create the admin account', '创建账户、管理启用状态，或为账户重置密码。': 'Create accounts, enable/disable them, or reset passwords.',
 '创建账户': 'Create account', '创建管理员并登录': 'Create admin and log in', '创建': 'Create',
 '切换模型或 GPU 池模式前，请先释放全部 session。': 'Release all sessions before switching model or GPU-pool mode.',
 '分钟': 'min', '分配策略': 'Allocation policy', '准备导出': 'Preparing export',
 '关闭 session 并释放 GPU，已保存的标注保留': 'Close the session and release the GPU; saved annotations are kept',
 '全部视频已打包': 'All videos packed', '允许已用显存上限（MiB）': 'Max used VRAM (MiB)', '允许利用率上限（%）': 'Max utilization (%)',
 '允许使用的显卡': 'Allowed GPUs', '停用账户会立即撤销该账户的旧登录。': 'Disabling an account revokes its logins immediately.',
 '停用': 'Disable', '修改自己的密码': 'Change my password',
 '修改白名单不终止已有 session。切换模型或 GPU 池模式需先释放所有 session；关闭 GPU 池会恢复旧单进程模式，无法提供独立进程和自动释放保障。':
    'Changing the allow-list does not end existing sessions. Switching model or GPU-pool mode needs all sessions released; turning the GPU pool off returns to the legacy single-process mode (no per-user process, no auto-release).',
 '修改密码': 'Change password', '修改失败，请重试': 'Change failed, please retry',
 '修改后需要使用新密码重新登录。项目、标注和 SAM session 保留。': 'You will log in again with the new password. Projects, annotations and SAM session are kept.',
 '保存配置': 'Save settings', '任务已排队，可以继续标注。': 'Job queued; you can keep labeling.',
 '仍有账户占用 GPU session，请先释放后再切换模型。': 'Some accounts still hold GPU sessions; release them before switching model.',
 '个账户': 'accounts', '个 session · 强制释放会中止当前推理。': 'sessions · Force release aborts the current inference.', '个': '',
 '两次输入的新密码不一致': 'The new passwords do not match', '两次输入的密码不一致': 'The passwords do not match',
 '不能停用自己的账户': 'You cannot disable your own account', '不能停用当前账户': 'Cannot disable the current account',
 '不能为其他账户创建项目': 'Cannot create projects for other accounts', '不存在': 'not found', '不可分配': 'Unavailable',
 '不占用': 'no', '不允许跨站修改数据': 'Cross-site modification not allowed', '下载导出结果': 'Download export',
}

def main(root):
    root = Path(root)
    files = [p for d in ('frontend/src', 'backend/app') for p in (root / d).rglob('*')
             if p.suffix in ('.ts', '.tsx', '.py') and p.is_file()]
    missing = set()
    for p in files:
        s = p.read_text(encoding='utf-8')
        if not re.search(CJK, s):
            continue
        for a, b in PRE.items():
            s = s.replace(a, b)
        def sub(m):
            t = m.group(0)
            if t not in T:
                missing.add(t); return t
            r = T[t]
            if r.startswith(' ') and m.start() > 0 and m.string[m.start() - 1] == ' ':
                r = r[1:]
            return r
        s = SEG.sub(sub, s)
        p.write_text(s, encoding='utf-8')
    left = [f'{p}: {l.strip()[:120]}' for p in files for l in p.read_text(encoding='utf-8').splitlines()
            if re.search(r'[一-鿿]', l)]
    if missing or left:
        print('UNTRANSLATED:', *sorted(missing), *left, sep='\n  ')
        sys.exit(1)
    print(f'translated {len(files)} files, no Chinese left')

if __name__ == '__main__':
    main(sys.argv[1])
