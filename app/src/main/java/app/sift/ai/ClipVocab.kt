package app.sift.ai

/** ~600 everyday concepts. Every picture is scored against all of them; the best matches become its tags. */
object ClipVocab {
    const val VERSION = 1
    class Entry(val tag: String, val prompt: String)

    private fun words(s: String) = s.split(',').map { it.trim() }.filter { it.isNotEmpty() }
    private fun photo(s: String) = words(s).map { Entry(it, "a photo of $it") }
    private fun doing(s: String) = words(s).map { Entry(it, "a photo of people $it") }
    private fun shot(s: String) = words(s).map { Entry(it, "a $it photo") }
    private fun screen(s: String) = words(s).map { Entry(it, "a screenshot of $it") }
    private fun image(s: String) = words(s).map { Entry(it, "an image of $it") }

    val entries: List<Entry> = (
        photo("dog,puppy,cat,kitten,bird,parrot,eagle,owl,chicken,duck,horse,cow,goat,sheep,pig,rabbit,monkey,gorilla,elephant,lion,tiger,bear,giraffe,zebra,deer,wolf,fox,snake,lizard,crocodile,turtle,frog,fish,shark,dolphin,whale,butterfly,bee,spider,ant,camel,donkey,squirrel,rat,bat") +
        photo("rice,jollof rice,fried rice,pasta,noodles,pizza,burger,sandwich,french fries,grilled meat,fish dish,soup,stew,beans,yam,plantain,bread,cake,cookies,ice cream,chocolate,candy,doughnut,pancakes,eggs,salad,fruit,banana,apple,orange,mango,pineapple,watermelon,tomato,onion,pepper,potato,vegetables,nuts,coffee,tea,juice,soda,water bottle,beer,wine,cocktail,smoothie,breakfast,lunch,dinner,snack,dessert,street food,barbecue,seafood,sushi,shawarma,suya,meat pie,puff puff,egusi soup,pounded yam,akara,moi moi,zobo drink,cooking in a kitchen,baking,ingredients,restaurant meal") +
        photo("selfie,portrait,face,smile,group of people,crowd,child,baby,woman,man,couple,family,friends,hands,hair,beard,glasses,tattoo,makeup,braids,wedding,graduation,party,handshake,student,teacher,doctor,athlete,singer,dj,mirror selfie,sleeping person") +
        photo("dress,suit,t-shirt,hoodie,jacket,jeans,shoes,sneakers,heels,handbag,hat,cap,wristwatch,jewelry,necklace,ring,sunglasses,traditional attire,ankara fabric,agbada,lace fabric,uniform,football jersey,perfume,wig") +
        photo("beach,ocean,river,waterfall,lake,mountain,hill,forest,jungle,desert,farm,garden,park,field,sky,clouds,sunset,sunrise,night sky,stars,moon,rain,snow,storm,city street,skyscraper,bridge,road,highway,traffic,market,shop,supermarket,shopping mall,restaurant interior,cafe,hotel,airport,train station,bus stop,school,classroom,university,library,office,hospital,church,mosque,stadium,gym,kitchen,bedroom,living room,bathroom,balcony,rooftop,village,house,apartment building,construction site,parking lot") +
        photo("car,taxi,bus,truck,motorcycle,tricycle,bicycle,airplane,helicopter,boat,ship,train,tractor,ambulance,police car,race car,car interior,car dashboard,tyre") +
        photo("smartphone,laptop,desktop computer,keyboard,monitor,tablet,headphones,speaker,camera,television,game console,game controller,wifi router,charger,power bank,battery,cable,usb flash drive,smartwatch,drone,microphone,circuit board,server,robot,printer,calculator,book,notebook,pen,paper,id card,passport,certificate,receipt,invoice,cash,coins,credit card,wallet,keys,lock,clock,calendar,map,flag,poster,banner,signboard,billboard,package,shopping bag,box,bottle,cup,plate,bowl,spoon,chair,table,sofa,bed,mirror,lamp,window,door,curtain,fan,air conditioner,fridge,washing machine,generator,solar panel,tools,toolbox,paint,candle,vase of flowers,toy,balloon,gift,trophy,medal") +
        photo("flowers,rose,tree,palm tree,leaves,grass,bush,cactus,rocks,sand,mud,fire,smoke,water drops,ice,fog,rainbow,lightning,volcano,cave,coral,farmland crops,maize,cassava,cocoa,mushroom,seeds,fruit tree,bamboo") +
        doing("running,jogging,walking,swimming,playing football,playing basketball,boxing,wrestling,doing yoga,working out,lifting weights,cycling,dancing,singing,praying,cooking,eating,drinking,shopping,driving,riding,studying,writing,typing,coding,reading,presenting,in a meeting,in an interview,protesting,celebrating,partying,playing games,fishing,farming,building,painting,cleaning,travelling,camping,hiking,fixing a car,hairdressing,barbing") +
        photo("football match,basketball game,tennis,golf,cricket,rugby,athletics race,esports,chess,ludo,card game,pool table,gym equipment,stadium crowd,referee,goal celebration,trophy ceremony,training session") +
        screen("a chat conversation,a whatsapp chat,a telegram chat,a group chat,an instagram profile,an instagram post,an instagram story,a tiktok video,a facebook post,a twitter post,a youtube video,a reddit post,a linkedin post,snapchat,an email inbox,an email message,phone notifications,a settings menu,a phone home screen,a lock screen,an app store page,a game menu,a game match result,a map with directions,a ride booking,a food delivery order,an online shopping page,a product listing,a cart checkout,a payment confirmation,a bank transfer receipt,a bank app balance,an airtime recharge,a data bundle purchase,a mobile money transaction,a crypto price chart,a stock chart,a trading app,a calculator,a calendar,a to-do list,a notes app,an alarm clock,a weather forecast,a news article,a blog post,a wikipedia page,search results,a browser page,a pdf document,a spreadsheet,a presentation slide,a code editor,terminal commands,an error message,a website design,an app design mockup,a login page,a form,a quiz,exam questions") +
        photo("handwritten notes,textbook page,whiteboard writing,printed document,filled form,bank statement,business card,letter,newspaper,magazine,price list,menu,ticket,boarding pass,timetable,flyer,award certificate,sticky notes,diagram,quote written on a background,meme text,handwritten letter") +
        image("anime character,cartoon,comic page,manga panel,illustration,drawing,sketch,painting,digital art,3d render,logo,icon,emoji,sticker,pattern,graphic design,poster design,infographic,collage,pixel art,wallpaper,abstract art,black and white photo,vintage photo,cinematic scene,movie poster,album cover,book cover") +
        shot("dark,bright,colorful,blurry,sharp,close-up,wide angle,aerial,night,indoor,outdoor,sunny,cloudy,minimalist,cluttered,crowded,empty,symmetrical,warm toned,cool toned,high contrast,low light,candid,posed,professional,funny,serious,romantic,peaceful,energetic,luxury") +
        photo("naira notes,dollar bills,bank building,atm,crypto coin,shop counter,market stall,delivery rider,office meeting,contract signing,price tag,discount sale sign") +
        photo("hospital bed,medicine pills,injection,stethoscope,x-ray,medical report,fitness tracker,healthy meal,skin care products,dental checkup,face mask,thermometer,baby clinic") +
        photo("church service,bible,quran,traditional wedding,cultural festival,masquerade,drummers,cultural dance,christmas decoration") +
        photo("lecture hall,exam hall,chemistry lab,math equations,physics diagram,biology diagram,periodic table,graduation gown,library shelves,flashcards,mind map")
    ).distinctBy { it.tag }

    val tags: List<String> = entries.map { it.tag }
    val size: Int get() = entries.size
}
