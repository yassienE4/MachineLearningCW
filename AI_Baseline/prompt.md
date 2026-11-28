Answer this in a single reply. Do not use any tools: do not read, search, list or run anything on this computer. Work only from the information in this message.

I have a CSV file called `used_cars.csv` with 14,556 used-car listings scraped from Hatla2ee, an Egyptian car-listings website. I want to predict the advertised price of a car (the `price` column, in Egyptian pounds) from the other information in the listing.

The columns are: id, title, year, ad_date, transmission, price, fingerprint, fuel, brand, model, color, class, km, city.

Here are 20 randomly chosen rows from the file:

```
id,title,year,ad_date,transmission,price,fingerprint,fuel,brand,model,color,class,km,city
7299311,BMW X5 2023,2023.0,,1,5800000,7299311-5800000,Gas,BMW,X5,,,"42,000 KM","Tagamo3 - New Cairo, Cairo"
7276167,Volkswagen Beetle 1972,1972.0,,0,90000,7276167-90000,Gas,Volkswagen,Beetle,,,"100,000 KM","Maadi, Cairo"
7248653,Peugeot 504 1978,1978.0,,0,160000,7248653-160000,Gas,Peugeot,504,,,"200,000 KM",Sohag
7256633,MG HS 2022,2022.0,,1,1100000,7256633-1100000,Diesel,MG,HS,,,"64,000 KM","6 October, Giza"
7260144,Peugeot Other 2016,2016.0,,1,650000,7260144-650000,Gas,Peugeot,Other,,,"122,000 KM","Nasr city, Cairo"
7301393,Chevrolet Lanos 2010,2010.0,,1,430000,7301393-430000,Gas,Chevrolet,Lanos,,,"36,000 KM","Nasr city, Cairo"
7290931,Hyundai Tucson GDI 2021,2021.0,,1,1350000,7290931-1350000,Gas,Hyundai,Tucson GDI,,,"68,000 KM","Nasr city, Cairo"
7257114,BMW 320i 2016,2016.0,,1,1460000,7257114-1460000,Gas,BMW,320i,,,"133,000 KM","Heliopolis, Cairo"
7279275,BMW 320i 2015,2015.0,,1,1180000,7279275-1180000,Gas,BMW,320i,,,"180,000 KM",Cairo
7260398,Skoda Octavia A4 1999,1999.0,,1,395000,7260398-395000,Gas,Skoda,Octavia A4,,,"224,000 KM","6 October, Giza"
7286400,BMW X3 2010,2010.0,,1,625000,7286400-625000,Gas,BMW,X3,,,"250,000 KM","Nasr city, Cairo"
7285347,Hyundai Accent RB 2024,2024.0,,1,870000,7285347-870000,Gas,Hyundai,Accent RB,,,"68,000 KM","Nasr city, Cairo"
7269307,Nissan Sentra 2020,2020.0,,1,680000,7269307-680000,Gas,Nissan,Sentra,,,"155,000 KM",Aswan
7289752,Kia Pride 1998,1998.0,,0,140000,7289752-140000,Gas,Kia,Pride,,,"155,000 KM",Giza
7257982,Suzuki Swift 1993,1993.0,,0,100000,7257982-100000,Gas,Suzuki,Swift,,,0 KM,"El Haram, Giza"
7297060,Volkswagen Tiguan 2023,2023.0,,1,1750000,7297060-1750000,Gas,Volkswagen,Tiguan,,,"150,000 KM","Tagamo3 - New Cairo, Cairo"
7300175,Jeep Liberty 2006,2006.0,,1,490000,7300175-490000,Gas,Jeep,Liberty,,,"170,000 KM","Tagamo3 - New Cairo, Cairo"
7284518,Porsche Cayenne 2022,2022.0,,1,5300000,7284518-5300000,Gas,Porsche,Cayenne,,,"59,000 KM","Tagamo3 - New Cairo, Cairo"
7302643,Hyundai Accent RB 2016,2016.0,,1,630000,7302643-630000,Gas,Hyundai,Accent RB,,,"214,000 KM","El Shorouk, Cairo"
7253453,Chery Tiggo 3 2019,2019.0,,1,590000,7253453-590000,Gas,Chery,Tiggo 3,,,"139,000 KM","El Haram, Giza"
```

Please write a complete Python script (pandas and scikit-learn; XGBoost or LightGBM are fine too) that:
1. loads `used_cars.csv` and prepares the data,
2. trains and tunes the model you think is best for this problem,
3. evaluates it on held-out data and prints MAE, RMSE, R² and MAPE.

Explain each decision you make. Give me the full script in one code block so I can run it as it is.
