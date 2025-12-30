#!/usr/bin/env python3
"""
NGIDS-DS Dataset Enhanced EDA Script
Merges multiple host log CSV files, adds time-based features, and performs comprehensive EDA
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
import re
from datetime import datetime
from collections import Counter
import warnings
import json

warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def load_and_merge_host_logs(ngidsds_dir, sample_size_per_file=50000):
    """Load and merge all NGIDS-DS host log CSV files with sampling for faster processing"""
    print("Loading and merging NGIDS-DS host log CSV files...")
    
    host_logs_dir = os.path.join(ngidsds_dir)
    all_data = []
    
    # Get all CSV files and sort them numerically
    csv_files = [f for f in os.listdir(host_logs_dir) if f.endswith('.csv')]
    csv_files.sort(key=lambda x: int(x.split('.')[0]))
    
    print(f"Found {len(csv_files)} host log files")
    
    for filename in csv_files:
        filepath = os.path.join(host_logs_dir, filename)
        print(f"Processing: {filename}")
        
        try:
            # Load CSV with proper column names
            df = pd.read_csv(filepath, names=[
                'date', 'time', 'pro_id', 'path', 'sys_call', 'event_id', 
                'attack_cat', 'attack_subcat', 'label'
            ])
            
            print(f"  Loaded {len(df)} rows")
            
            # Sample data for faster processing (take random sample from each file)
            if len(df) > sample_size_per_file:
                df_sampled = df.sample(n=sample_size_per_file, random_state=42)
                print(f"  Sampled {len(df_sampled)} rows")
            else:
                df_sampled = df
            
            # Add source file info
            df_sampled['source_file'] = filename
            df_sampled['file_id'] = int(filename.split('.')[0])
            
            all_data.append(df_sampled)
            
        except Exception as e:
            print(f"  Error loading {filename}: {e}")
    
    # Merge all dataframes
    if all_data:
        merged_df = pd.concat(all_data, ignore_index=True)
        print(f"\nTotal merged data: {len(merged_df)} rows from {len(all_data)} files")
        return merged_df
    else:
        print("No data loaded!")
        return None

def categorize_system_call(sys_call):
    """Categorize system calls into groups"""
    if pd.isna(sys_call):
        return 'unknown'
    
    sys_call = int(sys_call)
    
    # System call categories based on Linux system calls
    if sys_call in [0, 1, 2, 3]:  # read, write, open, close
        return 'file_operations'
    elif sys_call in [4, 5, 6, 7, 8, 9]:  # stat, fstat, lstat, poll, lseek, mmap
        return 'file_metadata'
    elif sys_call in [10, 11, 12, 13, 14, 15]:  # mprotect, munmap, brk, rt_sigaction, rt_sigprocmask, rt_sigreturn
        return 'memory_management'
    elif sys_call in [16, 17, 18, 19, 20]:  # ioctl, pread64, pwrite64, readv, writev
        return 'io_operations'
    elif sys_call in [21, 22, 23, 24, 25]:  # access, pipe, select, sched_yield, mremap
        return 'process_control'
    elif sys_call in [26, 27, 28, 29, 30]:  # msync, mincore, madvise, shmget, shmat
        return 'shared_memory'
    elif sys_call in [31, 32, 33, 34, 35]:  # shmctl, dup, dup2, pause, nanosleep
        return 'process_management'
    elif sys_call in [36, 37, 38, 39, 40]:  # getitimer, alarm, setitimer, getpid, sendfile
        return 'signals_timers'
    elif sys_call in [41, 42, 43, 44, 45]:  # socket, connect, accept, sendto, recvfrom
        return 'network'
    elif sys_call in [46, 47, 48, 49, 50]:  # sendmsg, recvmsg, shutdown, bind, listen
        return 'network_advanced'
    elif sys_call in [51, 52, 53, 54, 55]:  # getsockname, getpeername, socketpair, setsockopt, getsockopt
        return 'network_config'
    elif sys_call in [56, 57, 58, 59, 60]:  # clone, fork, vfork, execve, exit
        return 'process_creation'
    elif sys_call in [61, 62, 63, 64, 65]:  # wait4, kill, uname, semget, semop
        return 'process_synchronization'
    elif sys_call in [66, 67, 68, 69, 70]:  # semctl, shmdt, msgget, msgsnd, msgrcv
        return 'ipc'
    elif sys_call in [71, 72, 73, 74, 75]:  # msgctl, fcntl, flock, fsync, fdatasync
        return 'file_control'
    elif sys_call in [76, 77, 78, 79, 80]:  # truncate, ftruncate, getdents, getcwd, chdir
        return 'directory_operations'
    elif sys_call in [81, 82, 83, 84, 85]:  # fchdir, rename, mkdir, rmdir, creat
        return 'file_creation'
    elif sys_call in [86, 87, 88, 89, 90]:  # link, unlink, symlink, readlink, chmod
        return 'file_permissions'
    elif sys_call in [91, 92, 93, 94, 95]:  # fchmod, chown, fchown, lchown, umask
        return 'ownership'
    elif sys_call in [96, 97, 98, 99, 100]:  # gettimeofday, getrlimit, getrusage, sysinfo, times
        return 'system_info'
    else:
        return 'other'

def convert_to_binary_classification(df):
    """Convert multi-class labels to binary (normal/attack)"""
    print("\nConverting to binary classification...")
    
    # Create binary label
    df['binary_label'] = df['label'].apply(lambda x: 'attack' if x == 1 else 'normal')
    
    # Print label distribution
    print("Binary label distribution:")
    print(df['binary_label'].value_counts())
    
    print("\nOriginal label distribution:")
    print(df['label'].value_counts())
    
    return df

def select_model_compatible_features(df):
    """Select features that are suitable for ML models"""
    print("\nSelecting model-compatible features...")
    
    # Core features for ML models
    model_features = [
        'pro_id', 'sys_call', 'event_id', 'hour', 'day_of_week', 'day_of_month',
        'is_attack', 'binary_label', 'multi_class_label', 'source_file', 'file_id'
    ]
    
    # Check which features exist in the dataframe
    available_features = [col for col in model_features if col in df.columns]
    missing_features = [col for col in model_features if col not in df.columns]
    
    print(f"Available features: {len(available_features)}")
    print(f"Missing features: {len(missing_features)}")
    
    if missing_features:
        print(f"Missing: {missing_features}")
    
    # Select available features
    selected_df = df[available_features].copy()
    
    print(f"Final selected features: {list(selected_df.columns)}")
    print(f"Final shape: {selected_df.shape}")
    
    return selected_df

def preprocess_ngidsds_data(df):
    """Preprocess NGIDS-DS data for analysis"""
    print("\nPreprocessing NGIDS-DS data...")
    
    # Create datetime column
    df['datetime'] = pd.to_datetime(df['date'] + ' ' + df['time'], format='%d/%m/%Y %H:%M:%S')
    
    # Create binary label for easier analysis
    df['is_attack'] = (df['label'] == 1).astype(int)
    
    # Extract hour, day of week, day of month for temporal analysis
    df['hour'] = df['datetime'].dt.hour
    df['day_of_week'] = df['datetime'].dt.day_name()
    df['day_of_month'] = df['datetime'].dt.day
    
    # Clean attack categories (handle 'normal' vs null values)
    df['attack_cat_clean'] = df['attack_cat'].fillna('normal')
    df['attack_subcat_clean'] = df['attack_subcat'].fillna('normal')

    # Create multi-class target for Analyst model
    df['multi_class_label'] = df.apply(lambda row: f"{row['attack_cat']}_{row['attack_subcat']}" if row['is_attack'] == 1 else 'normal', axis=1)
    
    # Extract process information
    df['process_name'] = df['path'].apply(lambda x: os.path.basename(str(x)) if pd.notna(x) else 'unknown')
    df['process_dir'] = df['path'].apply(lambda x: os.path.dirname(str(x)) if pd.notna(x) else 'unknown')
    
    # Categorize system calls into groups
    df['sys_call_group'] = df['sys_call'].apply(categorize_system_call)
    
    # Create system process indicator (common system processes)
    system_processes = ['systemd', 'kthreadd', 'ksoftirqd', 'kworker', 'migration', 
                       'rcu_sched', 'rcu_bh', 'lru-add-drain', 'watchdog', 'cpuhp',
                       'kdevtmpfs', 'netns', 'khungtaskd', 'oom_reaper', 'writeback',
                       'kcompactd0', 'ksmd', 'khugepaged', 'kintegrityd', 'kblockd',
                       'ata_sff', 'md', 'edac-poller', 'devfreq_wq', 'watchdogd',
                       'kworker', 'khelper', 'kacpid', 'kacpi_notify', 'kacpi_hotplug',
                       'ata_aux', 'ata_sff', 'ksuspend_usbd', 'khubd', 'kseriod',
                       'kmmcd', 'kpsmoused', 'khiddev', 'add-apt-repository',
                       'apt', 'apt-get', 'dpkg', 'systemctl', 'service', 'init',
                       'cron', 'cron.d', 'cron.daily', 'cron.hourly', 'cron.monthly',
                       'cron.weekly', 'logrotate', 'rsyslogd', 'systemd-logind',
                       'systemd-udevd', 'systemd-resolved', 'systemd-timesyncd',
                       'systemd-journald', 'systemd-user-sessions', 'systemd-machined',
                       'systemd-networkd', 'systemd-localed', 'systemd-hostnamed',
                       'systemd-random-seed', 'systemd-sysctl', 'systemd-sysusers',
                       'systemd-tmpfiles', 'systemd-firstboot', 'systemd-machine-id-setup',
                       'systemd-hwdb', 'systemd-importd', 'systemd-pull', 'systemd-delta',
                       'systemd-coredump', 'systemd-bootchart', 'systemd-analyze',
                       'systemd-notify', 'systemd-stdio-bridge', 'systemd-ask-password',
                       'systemd-reply-password', 'systemd-tty-ask-password-agent',
                       'systemd-cryptsetup', 'systemd-cryptsetup-generator',
                       'systemd-veritysetup', 'systemd-veritysetup-generator',
                       'systemd-homed', 'systemd-userdbd', 'systemd-oomd',
                       'systemd-pcrext', 'systemd-boot', 'systemd-boot-generator',
                       'systemd-sysext', 'systemd-confext', 'systemd-portable',
                       'systemd-socket-activate', 'systemd-socket-proxyd',
                       'systemd-update-utmp', 'systemd-update-done', 'systemd-tmpfiles-setup',
                       'systemd-tmpfiles-setup-dev', 'systemd-tmpfiles-clean',
                       'systemd-sysusers', 'systemd-sysctl', 'systemd-firstboot',
                       'systemd-machine-id-setup', 'systemd-hwdb', 'systemd-importd',
                       'systemd-pull', 'systemd-delta', 'systemd-coredump',
                       'systemd-bootchart', 'systemd-analyze', 'systemd-notify',
                       'systemd-stdio-bridge', 'systemd-ask-password',
                       'systemd-reply-password', 'systemd-tty-ask-password-agent',
                       'systemd-cryptsetup', 'systemd-cryptsetup-generator',
                       'systemd-veritysetup', 'systemd-veritysetup-generator',
                       'systemd-homed', 'systemd-userdbd', 'systemd-oomd',
                       'systemd-pcrext', 'systemd-boot', 'systemd-boot-generator',
                       'systemd-sysext', 'systemd-confext', 'systemd-portable',
                       'systemd-socket-activate', 'systemd-socket-proxyd',
                       'systemd-update-utmp', 'systemd-update-done', 'systemd-tmpfiles-setup',
                       'systemd-tmpfiles-setup-dev', 'systemd-tmpfiles-clean']
    
    df['is_system_process'] = df['process_name'].apply(lambda x: 1 if any(sys_proc in str(x).lower() for sys_proc in system_processes) else 0)
    
    # Create path depth feature
    df['path_depth'] = df['path'].apply(lambda x: len(str(x).split('/')) if pd.notna(x) else 0)
    
    # Create file extension feature
    df['file_extension'] = df['path'].apply(lambda x: os.path.splitext(str(x))[1] if pd.notna(x) else '')
    
    # Create process activity features
    df['process_syscall_combo'] = df['process_name'] + '_' + df['sys_call'].astype(str)
    
    print(f"Preprocessed data shape: {df.shape}")
    print(f"Attack rate: {df['is_attack'].mean():.4f}")
    
    return df

def comprehensive_eda(df, output_dir):
    """Perform comprehensive EDA and save all outputs"""
    print(f"\nPerforming comprehensive EDA...")
    print(f"Output directory: {output_dir}")
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Clean data for visualization (handle infinite values)
    print("Cleaning data for visualization...")
    df_clean = df.copy()
    
    # Replace infinite values with NaN
    df_clean = df_clean.replace([np.inf, -np.inf], np.nan)
    
    # For numeric columns, clip extreme values for visualization
    numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if col not in ['is_attack', 'is_system_process', 'pro_id', 'sys_call', 'event_id', 'file_id']:
            # Calculate percentiles to identify extreme values
            q1 = df_clean[col].quantile(0.01)
            q99 = df_clean[col].quantile(0.99)
            # Clip values to reasonable range for visualization
            df_clean[col] = df_clean[col].clip(lower=q1, upper=q99)
    
    print(f"Data cleaned for visualization. Shape: {df_clean.shape}")
    
    # 1. Basic Statistics
    print("1. Generating basic statistics...")
    basic_stats = df.describe()
    basic_stats.to_csv(os.path.join(output_dir, 'basic_statistics.csv'))
    
    # 2. Label Distribution Analysis
    print("2. Analyzing label distributions...")
    
    plt.figure(figsize=(15, 10))
    
    # Binary label distribution
    plt.subplot(2, 3, 1)
    label_counts = df['binary_label'].value_counts()
    plt.pie(label_counts.values, labels=label_counts.index, autopct='%1.1f%%', colors=['lightblue', 'lightcoral'])
    plt.title('Binary Label Distribution')
    
    # Attack rate by file
    plt.subplot(2, 3, 2)
    attack_rate_by_file = df.groupby('file_id')['is_attack'].mean().sort_values(ascending=False)
    plt.bar(range(len(attack_rate_by_file)), attack_rate_by_file.values, color='red', alpha=0.7)
    plt.title('Attack Rate by File ID')
    plt.xlabel('File ID')
    plt.ylabel('Attack Rate')
    plt.xticks(range(len(attack_rate_by_file)), attack_rate_by_file.index, rotation=45)
    
    # System call distribution
    plt.subplot(2, 3, 3)
    syscall_counts = df['sys_call'].value_counts().head(20)
    plt.bar(range(len(syscall_counts)), syscall_counts.values, color='green', alpha=0.7)
    plt.title('Top 20 System Calls')
    plt.xlabel('System Call ID')
    plt.ylabel('Count')
    plt.xticks(range(len(syscall_counts)), syscall_counts.index, rotation=90)
    
    # Process distribution
    plt.subplot(2, 3, 4)
    if 'process_name' in df.columns:
        process_counts = df['process_name'].value_counts().head(15)
        plt.barh(range(len(process_counts)), process_counts.values, color='orange', alpha=0.7)
        plt.yticks(range(len(process_counts)), process_counts.index)
        plt.title('Top 15 Processes')
        plt.xlabel('Count')
    else:
        plt.text(0.5, 0.5, 'Process name not available', ha='center', va='center', transform=plt.gca().transAxes)
        plt.title('Top 15 Processes')
    
    # System call groups
    plt.subplot(2, 3, 5)
    if 'sys_call_group' in df.columns:
        syscall_group_counts = df['sys_call_group'].value_counts()
        plt.pie(syscall_group_counts.values, labels=syscall_group_counts.index, autopct='%1.1f%%')
        plt.title('System Call Groups Distribution')
    else:
        plt.text(0.5, 0.5, 'System call groups not available', ha='center', va='center', transform=plt.gca().transAxes)
        plt.title('System Call Groups Distribution')
    
    # Attack rate by system call group
    plt.subplot(2, 3, 6)
    if 'sys_call_group' in df.columns:
        attack_rate_by_group = df.groupby('sys_call_group')['is_attack'].mean().sort_values(ascending=False)
        plt.bar(range(len(attack_rate_by_group)), attack_rate_by_group.values, color='purple', alpha=0.7)
        plt.title('Attack Rate by System Call Group')
        plt.xlabel('System Call Group')
        plt.ylabel('Attack Rate')
        plt.xticks(range(len(attack_rate_by_group)), attack_rate_by_group.index, rotation=45)
    else:
        plt.text(0.5, 0.5, 'System call groups not available', ha='center', va='center', transform=plt.gca().transAxes)
        plt.title('Attack Rate by System Call Group')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'label_analysis.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. Temporal Analysis
    print("3. Analyzing temporal patterns...")
    
    plt.figure(figsize=(15, 10))
    
    # Hourly attack rate
    plt.subplot(2, 3, 1)
    hourly_attack_rate = df.groupby('hour')['is_attack'].mean()
    plt.plot(hourly_attack_rate.index, hourly_attack_rate.values, marker='o', color='red', linewidth=2)
    plt.title('Attack Rate by Hour')
    plt.xlabel('Hour of Day')
    plt.ylabel('Attack Rate')
    plt.grid(True, alpha=0.3)
    
    # Day of week attack rate
    plt.subplot(2, 3, 2)
    day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    day_attack_rate = df.groupby('day_of_week')['is_attack'].mean().reindex(day_order)
    plt.bar(range(len(day_attack_rate)), day_attack_rate.values, color='blue', alpha=0.7)
    plt.title('Attack Rate by Day of Week')
    plt.xlabel('Day of Week')
    plt.ylabel('Attack Rate')
    plt.xticks(range(len(day_attack_rate)), day_attack_rate.index, rotation=45)
    
    # Day of month attack rate
    plt.subplot(2, 3, 3)
    day_month_attack_rate = df.groupby('day_of_month')['is_attack'].mean()
    plt.plot(day_month_attack_rate.index, day_month_attack_rate.values, marker='o', color='green', linewidth=2)
    plt.title('Attack Rate by Day of Month')
    plt.xlabel('Day of Month')
    plt.ylabel('Attack Rate')
    plt.grid(True, alpha=0.3)
    
    # Hourly activity volume
    plt.subplot(2, 3, 4)
    hourly_volume = df.groupby('hour').size()
    plt.bar(hourly_volume.index, hourly_volume.values, color='lightblue', alpha=0.7)
    plt.title('Activity Volume by Hour')
    plt.xlabel('Hour of Day')
    plt.ylabel('Number of Events')
    plt.grid(True, alpha=0.3)
    
    # Day of week activity volume
    plt.subplot(2, 3, 5)
    day_volume = df.groupby('day_of_week').size().reindex(day_order)
    plt.bar(range(len(day_volume)), day_volume.values, color='lightgreen', alpha=0.7)
    plt.title('Activity Volume by Day of Week')
    plt.xlabel('Day of Week')
    plt.ylabel('Number of Events')
    plt.xticks(range(len(day_volume)), day_volume.index, rotation=45)
    
    # Temporal heatmap
    plt.subplot(2, 3, 6)
    temporal_heatmap = df.groupby(['hour', 'day_of_week'])['is_attack'].mean().unstack(fill_value=0)
    sns.heatmap(temporal_heatmap, annot=True, fmt='.3f', cmap='Reds', cbar_kws={'label': 'Attack Rate'})
    plt.title('Attack Rate Heatmap: Hour vs Day')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'temporal_analysis.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 4. Process Analysis
    print("4. Analyzing process patterns...")
    
    plt.figure(figsize=(15, 10))
    
    # Top processes in attacks
    plt.subplot(2, 2, 1)
    if 'process_name' in df.columns:
        attack_processes = df[df['is_attack'] == 1]['process_name'].value_counts().head(15)
        plt.barh(range(len(attack_processes)), attack_processes.values, color='red', alpha=0.7)
        plt.yticks(range(len(attack_processes)), attack_processes.index)
        plt.title('Top 15 Processes in Attacks')
        plt.xlabel('Count')
    else:
        plt.text(0.5, 0.5, 'Process name not available', ha='center', va='center', transform=plt.gca().transAxes)
        plt.title('Top 15 Processes in Attacks')
    
    # Top normal processes
    plt.subplot(2, 2, 2)
    if 'process_name' in df.columns:
        normal_processes = df[df['is_attack'] == 0]['process_name'].value_counts().head(15)
        plt.barh(range(len(normal_processes)), normal_processes.values, color='blue', alpha=0.7)
        plt.yticks(range(len(normal_processes)), normal_processes.index)
        plt.title('Top 15 Normal Processes')
        plt.xlabel('Count')
    else:
        plt.text(0.5, 0.5, 'Process name not available', ha='center', va='center', transform=plt.gca().transAxes)
        plt.title('Top 15 Normal Processes')
    
    # System vs User processes in attacks
    plt.subplot(2, 2, 3)
    process_type_attacks = df[df['is_attack'] == 1].groupby('is_system_process').size()
    
    # Create dynamic labels based on the actual data
    if len(process_type_attacks) > 0:
        labels = []
        colors = []
        for idx, (is_system, count) in enumerate(process_type_attacks.items()):
            if is_system == 1:
                labels.append('System Processes')
                colors.append('lightgreen')
            else:
                labels.append('User Processes')
                colors.append('orange')
        
        plt.pie(process_type_attacks.values, labels=labels, autopct='%1.1f%%', colors=colors)
        plt.title('Attack Distribution: System vs User Processes')
    else:
        plt.text(0.5, 0.5, 'No attack data available', ha='center', va='center', transform=plt.gca().transAxes)
        plt.title('Attack Distribution: System vs User Processes')
    
    # System call groups in attacks vs normal
    plt.subplot(2, 2, 4)
    if 'sys_call_group' in df.columns:
        syscall_comparison = df.groupby(['sys_call_group', 'is_attack']).size().unstack(fill_value=0)
        syscall_comparison.plot(kind='bar', ax=plt.gca(), color=['blue', 'red'], alpha=0.7)
        plt.title('System Call Groups: Normal vs Attack')
        plt.xlabel('System Call Group')
        plt.ylabel('Count')
        plt.legend(['Normal', 'Attack'])
        plt.xticks(rotation=45)
    else:
        plt.text(0.5, 0.5, 'System call groups not available', ha='center', va='center', transform=plt.gca().transAxes)
        plt.title('System Call Groups: Normal vs Attack')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'process_analysis.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 5. System Call Analysis
    print("5. Analyzing system call patterns...")
    
    plt.figure(figsize=(15, 8))
    
    # Top system calls in attacks
    plt.subplot(1, 2, 1)
    attack_syscalls = df[df['is_attack'] == 1]['sys_call'].value_counts().head(20)
    plt.bar(range(len(attack_syscalls)), attack_syscalls.values, color='red', alpha=0.7)
    plt.title('Top 20 System Calls in Attacks')
    plt.xlabel('System Call ID')
    plt.ylabel('Count')
    plt.xticks(range(len(attack_syscalls)), attack_syscalls.index, rotation=90)
    
    # System call frequency comparison
    plt.subplot(1, 2, 2)
    normal_syscalls = df[df['is_attack'] == 0]['sys_call'].value_counts().head(20)
    common_syscalls = set(attack_syscalls.index) & set(normal_syscalls.index)
    
    if common_syscalls:
        common_list = list(common_syscalls)[:10]  # Top 10 common
        attack_counts = [attack_syscalls.get(sc, 0) for sc in common_list]
        normal_counts = [normal_syscalls.get(sc, 0) for sc in common_list]
        
        x = np.arange(len(common_list))
        width = 0.35
        
        plt.bar(x - width/2, normal_counts, width, label='Normal', color='blue', alpha=0.7)
        plt.bar(x + width/2, attack_counts, width, label='Attack', color='red', alpha=0.7)
        plt.title('Common System Calls: Normal vs Attack')
        plt.xlabel('System Call ID')
        plt.ylabel('Count')
        plt.xticks(x, common_list, rotation=90)
        plt.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'syscall_analysis.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 6. Feature Engineering Analysis
    print("6. Analyzing engineered features...")
    
    # Create some basic engineered features for analysis
    df_analysis = df.copy()
    
    # Process activity features
    df_analysis['process_syscall_combo'] = df_analysis['process_name'] + '_' + df_analysis['sys_call'].astype(str)
    df_analysis['path_length'] = df_analysis['path'].str.len()
    df_analysis['is_long_path'] = (df_analysis['path_length'] > 50).astype(int)
    
    # Temporal features
    df_analysis['is_weekend'] = df_analysis['day_of_week'].isin(['Saturday', 'Sunday']).astype(int)
    df_analysis['is_night'] = ((df_analysis['hour'] >= 22) | (df_analysis['hour'] <= 6)).astype(int)
    
    plt.figure(figsize=(15, 10))
    
    # Path length distribution
    plt.subplot(2, 2, 1)
    if 'path' in df_analysis.columns:
        df_analysis[df_analysis['is_attack'] == 0]['path_length'].hist(bins=50, alpha=0.7, label='Normal', color='blue', density=True)
        df_analysis[df_analysis['is_attack'] == 1]['path_length'].hist(bins=50, alpha=0.7, label='Attack', color='red', density=True)
        plt.title('Path Length Distribution')
        plt.xlabel('Path Length')
        plt.ylabel('Density')
        plt.legend()
    else:
        plt.text(0.5, 0.5, 'Path data not available', ha='center', va='center', transform=plt.gca().transAxes)
        plt.title('Path Length Distribution')
    
    # Weekend vs weekday attacks
    plt.subplot(2, 2, 2)
    if 'is_weekend' in df_analysis.columns:
        weekend_attacks = df_analysis.groupby('is_weekend')['is_attack'].mean()
        plt.bar(['Weekday', 'Weekend'], weekend_attacks.values, color=['blue', 'orange'], alpha=0.7)
        plt.title('Attack Rate: Weekday vs Weekend')
        plt.ylabel('Attack Rate')
    else:
        plt.text(0.5, 0.5, 'Weekend data not available', ha='center', va='center', transform=plt.gca().transAxes)
        plt.title('Attack Rate: Weekday vs Weekend')
    
    # Night vs day attacks
    plt.subplot(2, 2, 3)
    if 'is_night' in df_analysis.columns:
        night_attacks = df_analysis.groupby('is_night')['is_attack'].mean()
        plt.bar(['Day', 'Night'], night_attacks.values, color=['yellow', 'darkblue'], alpha=0.7)
        plt.title('Attack Rate: Day vs Night')
        plt.ylabel('Attack Rate')
    else:
        plt.text(0.5, 0.5, 'Night data not available', ha='center', va='center', transform=plt.gca().transAxes)
        plt.title('Attack Rate: Day vs Night')
    
    # Path depth distribution
    plt.subplot(2, 2, 4)
    if 'path_depth' in df_analysis.columns:
        df_analysis[df_analysis['is_attack'] == 0]['path_depth'].hist(bins=20, alpha=0.7, label='Normal', color='blue', density=True)
        df_analysis[df_analysis['is_attack'] == 1]['path_depth'].hist(bins=20, alpha=0.7, label='Attack', color='red', density=True)
        plt.title('Path Depth Distribution')
        plt.xlabel('Path Depth')
        plt.ylabel('Density')
        plt.legend()
    else:
        plt.text(0.5, 0.5, 'Path depth data not available', ha='center', va='center', transform=plt.gca().transAxes)
        plt.title('Path Depth Distribution')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'feature_analysis.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 7. Save processed data and statistics
    print("7. Saving processed data and statistics...")
    
    # Save processed data
    df.to_csv(os.path.join(output_dir, 'processed_ngidsds_data.csv'), index=False)
    
    # Save detailed statistics
    detailed_stats = {
        'total_samples': len(df),
        'attack_rate': df['is_attack'].mean(),
        'unique_processes': df['process_name'].nunique() if 'process_name' in df.columns else 0,
        'unique_system_calls': df['sys_call'].nunique(),
        'unique_system_call_groups': df['sys_call_group'].nunique() if 'sys_call_group' in df.columns else 0,
        'date_range': f"{df['datetime'].min()} to {df['datetime'].max()}" if 'datetime' in df.columns else 'N/A',
        'file_count': df['file_id'].nunique(),
        'system_process_rate': df['is_system_process'].mean() if 'is_system_process' in df.columns else 0,
        'avg_path_length': df['path'].str.len().mean() if 'path' in df.columns else 0,
        'avg_path_depth': df['path_depth'].mean() if 'path_depth' in df.columns else 0
    }
    
    with open(os.path.join(output_dir, 'dataset_statistics.json'), 'w') as f:
        json.dump(detailed_stats, f, indent=2, default=str)
    
    print("EDA completed successfully!")
    return detailed_stats, df

def main():
    """Main function to run the complete EDA pipeline"""
    print("NGIDS-DS Dataset EDA")
    print("=" * 50)
    
    # Set paths
    ngidsds_dir = "NGIDSDS"
    output_dir = "eda_output"
    
    # Load and merge data
    df = load_and_merge_host_logs(ngidsds_dir)
    if df is None:
        print("Failed to load data!")
        return
    
    # Preprocess data
    df = preprocess_ngidsds_data(df)
    
    # Convert to binary classification
    df = convert_to_binary_classification(df)
    
    # Perform comprehensive EDA with full dataset (don't select subset)
    eda_results, final_df = comprehensive_eda(df, output_dir)
    
    # Now select model-compatible features for saving
    df_model = select_model_compatible_features(df)
    df_model.to_csv(os.path.join(output_dir, 'processed_ngidsds_data.csv'), index=False)
    
    print(f"\nEDA Results Summary:")
    print(f"Total samples: {eda_results['total_samples']}")
    print(f"Attack rate: {eda_results['attack_rate']:.4f}")
    print(f"Unique processes: {eda_results['unique_processes']}")
    print(f"Unique system calls: {eda_results['unique_system_calls']}")
    print(f"Date range: {eda_results['date_range']}")

if __name__ == "__main__":
    main()
