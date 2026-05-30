# Spark Distributed Chatbot - System Hardware Profile Manifest

This document is the official, permanent master hardware profile manifest for the Spark Chatbot distributed system. It catalogs the system specifications of all three machines (Control PC, Node A, and Node B) to guide model quantization parameters, thread pools, and VRAM memory boundaries.

---

## 1. Node A (10.0.0.192 — Ubuntu Linux Desktop)
*Primary heavy inference, ComfyUI video/image generation, and vector store server.*

| Component | Specification | Details / Sub-system |
| :--- | :--- | :--- |
| **Role** | Execution Node A | Heavy Visuals & Audio Pipeline |
| **OS** | **Ubuntu 26.04 LTS** | Kernel: `7.0.0-15-generic`, Windowing: Wayland |
| **CPU** | **AMD Ryzen™ 9 5950X** | 16 Cores / 32 Threads |
| **System RAM** | **128.0 GiB DDR4** | High-capacity buffer for multi-model serving |
| **Storage** | **2.0 TB SSD** | High-speed NVMe Gen4 drive |
| **Motherboard** | MSI MS-7C91 | PCIe Gen4 support for dual-GPU bus bandwidth |
| **GPU 0 (Primary)**| **NVIDIA GeForce RTX 3090** | **24 GB GDDR6X VRAM** (Active in ComfyUI video/image) |
| **GPU 1 (Secondary)**| **NVIDIA GeForce RTX 3060** | **12 GB GDDR6 VRAM** (Active in Audio/Music pipeline) |

---

## 2. Node B (10.0.0.162 — Windows 11 Desktop)
*Text LLM interface coordinator, vocal synthesis (TTS), and audio transcription (STT) server.*

| Component | Specification | Details / Sub-system |
| :--- | :--- | :--- |
| **Role** | Execution Node B | Text, Voice Synthesis, & Transcription |
| **OS** | **Microsoft Windows 11 Pro** | Version: `10.0.26200` Build `26200` |
| **CPU** | **AMD Ryzen™ 9 5900X** | 12 Cores / 24 Threads |
| **System RAM** | **32.0 GB DDR4** | Dual-channel performance configuration |
| **Storage** | SSD System Partition | High-speed local SSD storage |
| **Motherboard** | Gigabyte X570 AORUS ELITE WIFI | PCIe Gen4 bandwidth capability |
| **GPU 0 (Primary)**| **NVIDIA GeForce RTX 3060 Ti** | **8 GB GDDR6 VRAM** (Active in Ollama Text & STT) |
| **GPU 1 (Secondary)**| **NVIDIA GeForce RTX 3060** | **12 GB GDDR6 VRAM** (Active in Voice Synthesis/TTS) |

---

## 3. Control Laptop (10.0.0.244 — Windows 11 Portable)
*Local development workstation, administrative console, and repository controller.*

| Component | Specification | Details / Sub-system |
| :--- | :--- | :--- |
| **Role** | Control PC | Code Repository, GUI Hub, & Model Vault |
| **OS** | **Microsoft Windows 11 Pro** | Version: `10.0.26200` Build `26200` |
| **CPU** | **Intel® Core™ i7-1065G7** | 4 Cores / 8 Threads |
| **System RAM** | **32.0 GB** | Solid multi-tasking RAM headroom |
| **Storage** | Local SSD | Contains `C:\models vault` (Master models registry) |
| **Hardware Model** | **Microsoft Surface Book 3** | Surface_Book_3_1899 |
| **GPU (Base)** | **NVIDIA GeForce GTX 1660 Super**| **6 GB GDDR6 VRAM** (Local CUDA acceleration) |
