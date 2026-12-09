package app.sift.ai

class ClipLabel(val prompt: String, val folder: String, val tags: List<String>)

/** What the visual AI can recognize. Add a line to teach it something new (bump VERSION so the cache is rebuilt). */
object ClipLabels {
    const val VERSION = 1
    private fun L(p: String, f: String, t: String) = ClipLabel(p, f, t.split(','))

    val all: List<ClipLabel> = listOf(
        L("a selfie of a person", "People & Selfies", "selfie,portrait,person"),
        L("a close-up photo of a person's face", "People & Selfies", "portrait,face,person"),
        L("a group photo of friends", "People & Selfies", "friends,group,people"),
        L("a family photo", "People & Selfies", "family,people"),
        L("a photo of a baby or small child", "People & Selfies", "kids,child"),
        L("a photo of people at a party or wedding", "People & Selfies", "event,party,people"),

        L("a photo of a dog", "Animals & Pets", "dog,pet,animal"),
        L("a photo of a cat", "Animals & Pets", "cat,pet,animal"),
        L("a photo of a bird", "Animals & Pets", "bird,animal"),
        L("a photo of a monkey or a gorilla", "Animals & Pets", "monkey,gorilla,wildlife,animal"),
        L("a photo of a wild animal in nature", "Animals & Pets", "wildlife,animal"),
        L("a photo of a horse, cow, goat or sheep", "Animals & Pets", "farm,animal"),
        L("a photo of a fish or sea animal", "Animals & Pets", "fish,sea,animal"),
        L("a photo of an insect or a snake", "Animals & Pets", "insect,reptile,animal"),

        L("a photo of a plate of cooked food", "Recipes & Food", "food,meal"),
        L("a photo of a dessert or a cake", "Recipes & Food", "dessert,cake,sweet"),
        L("a photo of a drink or a cup of coffee", "Recipes & Food", "drink,beverage"),
        L("a photo of fruits or vegetables", "Recipes & Food", "fruit,vegetable,fresh"),
        L("a photo of someone cooking in a kitchen", "Recipes & Food", "cooking,kitchen"),
        L("a photo of pizza, burgers or fast food", "Recipes & Food", "fastfood,snack"),

        L("a landscape photo of mountains or hills", "Nature & Scenery", "mountain,landscape,nature"),
        L("a photo of a beach and the sea", "Nature & Scenery", "beach,sea,nature"),
        L("a photo of a sunset or a sunrise sky", "Nature & Scenery", "sunset,sky,nature"),
        L("a photo of flowers or plants", "Nature & Scenery", "flowers,plants,nature"),
        L("a photo of a forest or trees", "Nature & Scenery", "forest,trees,nature"),
        L("a photo of a river or a waterfall", "Nature & Scenery", "river,water,nature"),

        L("a photo of a city street with tall buildings", "Travel & Places", "city,street,buildings"),
        L("a photo of a famous landmark or monument", "Travel & Places", "landmark,travel"),
        L("a photo from an airplane window or an airport", "Travel & Places", "flight,airport,travel"),
        L("a photo of a hotel room or a resort", "Travel & Places", "hotel,vacation,travel"),
        L("a photo of a busy market", "Travel & Places", "market,crowd"),

        L("a photo of a car", "Cars & Vehicles", "car,vehicle"),
        L("a photo of a motorcycle", "Cars & Vehicles", "motorcycle,vehicle"),
        L("a photo of a truck or a bus", "Cars & Vehicles", "truck,bus,vehicle"),

        L("a photo of a person wearing a stylish outfit", "Fashion & Style", "outfit,style,fashion"),
        L("a photo of shoes or sneakers", "Fashion & Style", "shoes,sneakers,fashion"),
        L("a photo of clothes or a dress", "Fashion & Style", "clothes,dress,fashion"),
        L("a photo of a hairstyle or braids", "Fashion & Style", "hair,hairstyle"),
        L("a photo of jewelry or a wristwatch", "Fashion & Style", "jewelry,watch"),

        L("a photo of a gym workout", "Fitness & Health", "gym,workout,fitness"),
        L("a photo of a person running or exercising outdoors", "Fitness & Health", "running,exercise,fitness"),
        L("a photo of a football match", "Sports", "football,match,sport"),
        L("a photo of a basketball game", "Sports", "basketball,sport"),
        L("a photo of an athlete playing a sport", "Sports", "athlete,sport"),

        L("a screenshot of a video game", "Games & Anime", "game,gaming,screenshot"),
        L("an anime character illustration", "Games & Anime", "anime,character"),
        L("a cartoon character", "Games & Anime", "cartoon,character"),

        L("a meme with funny text on an image", "Memes & Funny", "meme,funny"),
        L("a funny reaction image", "Memes & Funny", "funny,reaction"),
        L("an image with an inspirational quote written on it", "Inspiration Quotes", "quote,motivation,text"),
        L("a motivational poster with big text", "Inspiration Quotes", "quote,motivation,poster"),

        L("a screenshot of a chat conversation with message bubbles", "Chats & Messages", "chat,messages,screenshot"),
        L("a screenshot of a whatsapp conversation", "Chats & Messages", "whatsapp,chat,screenshot"),
        L("a screenshot of an instagram or social media profile", "Social Media", "profile,account,social,screenshot"),
        L("a screenshot of a tiktok video", "Social Media", "tiktok,video,screenshot"),
        L("a screenshot of a social media post with likes and comments", "Social Media", "post,social,screenshot"),
        L("a screenshot of a tweet or a facebook post", "Social Media", "post,social,screenshot"),

        L("a screenshot of a terminal with command line text", "Code & Terminal", "terminal,command,code"),
        L("a screenshot of source code in a code editor", "Code & Terminal", "code,programming"),
        L("a screenshot of an error message", "Code & Terminal", "error,bug"),

        L("a screenshot of a bank transfer receipt", "Receipts & Payments", "receipt,transfer,payment"),
        L("a photo of a printed receipt or an invoice", "Receipts & Payments", "receipt,invoice"),
        L("a photo of an identity card", "Documents & IDs", "id,document"),
        L("a photo of a passport", "Documents & IDs", "passport,document"),
        L("a photo of a printed document or a form", "Documents & IDs", "document,paper"),

        L("a photo of handwritten notes", "Study & Notes", "notes,handwritten,study"),
        L("a photo of a textbook page", "Study & Notes", "textbook,study"),
        L("a photo of a whiteboard or a classroom board", "Study & Notes", "class,board,study"),
        L("a screenshot of presentation slides", "Study & Notes", "slides,presentation"),

        L("a screenshot of a mobile app interface design", "Design & UI", "app,ui,design"),
        L("a screenshot of a website design", "Design & UI", "website,design"),
        L("a graphic design poster or flyer", "Design & UI", "poster,flyer,design"),

        L("a screenshot of a news article", "News & Articles", "news,article"),
        L("a photo of a newspaper or magazine page", "News & Articles", "newspaper,magazine"),

        L("a christmas or holiday greeting card", "Greetings & Holidays", "christmas,holiday,greeting"),
        L("a birthday greeting image with balloons or a cake", "Greetings & Holidays", "birthday,greeting"),
        L("a happy new year greeting image", "Greetings & Holidays", "new year,greeting"),

        L("an album cover artwork", "Music & Songs", "album,music"),
        L("a photo of a concert or a stage performance", "Music & Songs", "concert,performance"),
        L("a screenshot of a music player", "Music & Songs", "music,player"),

        L("a screenshot of a stock or crypto price chart", "Money & Business", "chart,crypto,trading"),
        L("a photo of money, cash or banknotes", "Money & Business", "money,cash"),
        L("a business presentation or a startup pitch", "Money & Business", "business,startup"),

        L("a photo of a smartphone", "Gadgets & Tech", "phone,gadget"),
        L("a photo of a laptop or a computer", "Gadgets & Tech", "laptop,computer"),
        L("a photo of headphones or electronic gadgets", "Gadgets & Tech", "gadget,electronics"),
        L("a photo of computer hardware or a circuit board", "Gadgets & Tech", "hardware,electronics"),

        L("a photo of a living room interior", "Home & Interiors", "interior,living room"),
        L("a photo of furniture or home decor", "Home & Interiors", "furniture,decor"),
        L("a photo of a bedroom", "Home & Interiors", "bedroom,interior"),

        L("a pencil drawing or a sketch on paper", "Art & Drawings", "drawing,sketch,art"),
        L("a painting or a piece of digital artwork", "Art & Drawings", "painting,artwork"),

        L("a photo of a product for sale", "Shopping & Products", "product,shopping"),
        L("a screenshot of an online shopping app", "Shopping & Products", "shopping,app"),
        L("a screenshot of a map with directions", "Maps & Navigation", "map,directions,location"),

        // "none of the above" anchors: when these win, the item is left Unsorted instead of guessed
        L("a blurry or very dark photo", "", "blurry"),
        L("a screenshot of a phone home screen with app icons", "", "homescreen"),
        L("a screenshot of phone settings", "", "settings")
    )
}
