
import discord
from discord.ext import commands
import random
import asyncio
import os
import numpy as np

from keras.models import load_model
from PIL import Image, ImageOps

# Configurações
TOKEN = ""

MODEL_PATH = "keras_Model.h5"
LABELS_PATH = "labels.txt"

bot = commands.Bot(
    command_prefix="!",
    intents=discord.Intents.all()
)

# Carrega o modelo apenas uma vez
model = load_model(MODEL_PATH, compile=False)

# Carrega os nomes das classes
with open(LABELS_PATH, "r") as arquivo:
    class_names = arquivo.readlines()


def get_class(model_path, labels_path, image_path):

    np.set_printoptions(suppress=True)

    data = np.ndarray(
        shape=(1, 224, 224, 3),
        dtype=np.float32
    )

    image = Image.open(image_path).convert("RGB")

    size = (224, 224)

    image = ImageOps.fit(
        image,
        size,
        Image.Resampling.LANCZOS
    )

    image_array = np.asarray(image)

    normalized_image_array = (
        image_array.astype(np.float32) / 127.5
    ) - 1

    data[0] = normalized_image_array

    prediction = model.predict(data, verbose=0)

    index = np.argmax(prediction)

    class_name = class_names[index].strip()

    # Remove o número do começo do rótulo
    if len(class_name) >= 2 and class_name[0].isdigit():
        class_name = class_name[2:].strip()

    confidence_score = float(prediction[0][index])

    return class_name, confidence_score


@bot.event
async def on_ready():
    print("Bot ligado!")
    print("Reconhecedor de imagens ativado!")


@bot.command()
async def imagem(ctx):

    if ctx.message.attachments:

        attachment = ctx.message.attachments[0]

        if not attachment.content_type or not attachment.content_type.startswith("image/"):
            await ctx.send("Isso não parece ser uma imagem!")
            return

        nome = str(random.randint(1000, 9999)) + "_" + attachment.filename

        await attachment.save(nome)

        await ctx.send("Imagem recebida! Estou analisando...")

        try:
            classe, confianca = await asyncio.to_thread(
                get_class,
                MODEL_PATH,
                LABELS_PATH,
                nome
            )

            porcentagem = confianca * 100

            await ctx.send(
                "Resultado da análise!\n"
                "Identifiquei: **" + classe + "**\n"
                "Confiança: **" + str(round(porcentagem, 2)) + "%**"
            )

        except Exception as erro:
            await ctx.send("Ocorreu um erro ao analisar a imagem.")
            print("Erro:", erro)

        finally:
            if os.path.exists(nome):
                os.remove(nome)

    else:
        await ctx.send("Você precisa enviar uma imagem!")


bot.run(TOKEN)

