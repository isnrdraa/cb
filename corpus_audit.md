-- =============================================
-- FTI RAG Chatbot - Database Schema
-- Import ini ke MySQL/MariaDB
-- =============================================

-- Buat database jika belum ada
CREATE DATABASE IF NOT EXISTS `chatbot`
  DEFAULT CHARACTER SET utf8mb4
  COLLATE utf8mb4_unicode_ci;

USE `chatbot`;

-- =============================================
-- Tabel: conversations
-- Menyimpan sesi percakapan (setiap chat punya ID unik)
-- =============================================
CREATE TABLE IF NOT EXISTS `conversations` (
    `id` VARCHAR(64) NOT NULL PRIMARY KEY,
    `platform` VARCHAR(20) NOT NULL COMMENT 'Platform: web, telegram',
    `user_id` VARCHAR(100) DEFAULT NULL COMMENT 'ID user (browser UUID / telegram user ID)',
    `created_at` TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    `updated_at` TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    INDEX `idx_platform_user` (`platform`, `user_id`),
    INDEX `idx_updated` (`updated_at`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- =============================================
-- Tabel: conversation_messages
-- Menyimpan setiap pesan dalam percakapan
-- (chat dari user & response AI)
-- =============================================
CREATE TABLE IF NOT EXISTS `conversation_messages` (
    `id` INT AUTO_INCREMENT PRIMARY KEY,
    `conversation_id` VARCHAR(64) NOT NULL COMMENT 'ID sesi chat',
    `role` ENUM('user', 'assistant') NOT NULL COMMENT 'Pengirim: user atau assistant (AI)',
    `content` TEXT NOT NULL COMMENT 'Isi pesan',
    `vote` TINYINT DEFAULT NULL COMMENT 'User feedback: -1=downvote, 1=upvote, NULL=no vote',
    `created_at` TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (`conversation_id`) REFERENCES `conversations`(`id`) ON DELETE CASCADE,
    INDEX `idx_conv_time` (`conversation_id`, `created_at`),
    INDEX `idx_vote` (`vote`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
