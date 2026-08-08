import os
import cv2
import logging
import subprocess
from telegram import Update
from telegram.ext import ApplicationBuilder, ContextTypes, CommandHandler, MessageHandler, filters
from realesrgan import RealESRGANer
from basicsr.archs.rrdbnet_arch import RRDBNet

# Loglarni sozlash
logging.basicConfig(
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    level=logging.INFO
)

# 1. AI Modelini yuklash va sozlash (Real-ESRGAN x4)
model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)

upscaler = RealESRGANer(
    scale=4,
    model_path='https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth',
    model=model,
    tile=200,       # Server RAM- xotirasini tejash uchun bo'laklab ishlaydi
    tile_pad=10,
    pre_pad=0,
    half=False      # CPU rejimi uchun
)

# /start buyrug'i
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Salom! Menga sifatini oshirmoqchi bo'lgan rasm yoki videongizni yuboring.\n"
        "Men uni AI yordamida 4K / HD ko'rinishga keltirib beraman."
    )

# Rasmlar bilan ishlash
async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    msg = await update.message.reply_text("📥 Rasm qabul qilindi. Sifat 4K ga oshirilmoqda...")
    
    input_path = f"input_{update.message.message_id}.jpg"
    output_path = f"output_4k_{update.message.message_id}.jpg"
    
    try:
        # Eng yuqori sifatli rasmni yuklab olish
        photo_file = await update.message.photo[-1].get_file()
        await photo_file.download_to_drive(input_path)
        
        # OpenCv orqali o'qish va AI bilan ishlov berish
        img = cv2.imread(input_path, cv2.IMREAD_UNCHANGED)
        output, _ = upscaler.enhance(img, outscale=4)
        cv2.imwrite(output_path, output)
        
        await msg.edit_text("📤 Tayyor! Hujjat ko'rinishida yuborilmoqda...")
        await update.message.reply_document(
            document=open(output_path, 'rb'),
            caption="✨ 4K sifatga oshirilgan rasm."
        )
        await msg.delete()

    except Exception as e:
        logging.error(f"Rasmda xatolik: {e}")
        await msg.edit_text("❌ Rasmni qayta ishlashda xatolik yuz berdi.")
        
    finally:
        # Keshlangan fayllarni o'chirish
        for path in [input_path, output_path]:
            if os.path.exists(path):
                os.remove(path)

# Videolar bilan ishlash (FFmpeg yordamida rezolyutsiyani oshirish va bitrateni ko'tarish)
async def handle_video(update: Update, context: ContextTypes.DEFAULT_TYPE):
    msg = await update.message.reply_text("📥 Video qabul qilindi. Qayta ishlanmoqda (bu biroz vaqt olishi mumkin)...")
    
    input_path = f"input_{update.message.message_id}.mp4"
    output_path = f"output_4k_{update.message.message_id}.mp4"
    
    try:
        video_file = await update.message.video.get_file()
        await video_file.download_to_drive(input_path)
        
        # FFmpeg orqali video sifatini oshirish va 4K rezolyutsiyaga (3840x2160) o'tkazish
        ffmpeg_cmd = [
            'ffmpeg', '-i', input_path,
            '-vf', 'scale=3840:2160:flags=lanczos',
            '-c:v', 'libx264',
            '-crf', '18',
            '-preset', 'slow',
            '-c:a', 'copy',
            output_path
        ]
        
        subprocess.run(ffmpeg_cmd, check=True)
        
        await msg.edit_text("📤 Video 4K formatga o'tkazildi! Yuborilmoqda...")
        await update.message.reply_video(
            video=open(output_path, 'rb'),
            caption="🎬 4K sifatga keltirilgan video."
        )
        await msg.delete()

    except Exception as e:
        logging.error(f"Videoda xatolik: {e}")
        await msg.edit_text("❌ Videoni qayta ishlashda xatolik yuz berdi.")
        
    finally:
        for path in [input_path, output_path]:
            if os.path.exists(path):
                os.remove(path)

if __name__ == "__main__":
    # Bot tokenini muhit o'zgaruvchisidan (Environment Variable) olish
    # Agar loyihada ishlatilayotgan bo'lsa BOT_TOKEN nomli variable Railway'ga kiritiladi
    TOKEN = os.getenv("BOT_TOKEN", "8331786880:AAHXKpVVgeAzV1h5GnF2337L0x18FLAT8cQ")
    
    app = ApplicationBuilder().token(TOKEN).build()
    
    app.add_handler(CommandHandler("start", start))
    app.add_handler(MessageHandler(filters.PHOTO, handle_photo))
    app.add_handler(MessageHandler(filters.VIDEO, handle_video))
    
    print("Bot ishga tushdi...")
    app.run_polling()
  
