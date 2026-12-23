manifest {
    apiVersion = 2,
    name = "Lesser Demon Prayer-Safe Farmer",
    version = "1.0.0",
    author = "ranged-l2",
    description = "Audits ammo and prayer potions, restocks, and farms Lesser demons inside a safe area box.",
    category = "Strategist",
    tags = { "l2", "ranged", "combat", "prayer" },
    settings = {
        minArrows = { type = "number", default = 100, min = 20, max = 5000, label = "Minimum arrows" },
        prayPots = { type = "number", default = 3, min = 1, max = 10, label = "Prayer potions" },
    },
    capabilities = {},
}

local phase = "AUDIT"
local arrows = 0
local swings = 0
local foodUsed = 0

return {
    tick = function(api: Api)
        local rng = api.stat("Ranged")
        local pry = api.stat("Prayer")
        if rng == nil or pry == nil or rng.base < 50 or pry.base < 37 then
            api.stop("Stats too low for Lesser demon farming")
        end

        arrows = api.equipment.count("Rune arrow")
        if arrows < api.settings.num("minArrows", 100) then
            api.stop("Insufficient Rune arrows: " .. tostring(arrows))
        end

        phase = "SHOP_FOOD"
        api.shop.buy({ keeper = "Shop keeper", item = "Lobster", quantity = 4 })

        local needPot = math.max(0, api.settings.num("prayPots", 3) - api.inventory.count("Prayer potion(4)"))
        if needPot > 0 then
            phase = "FETCH_PRAY"
            api.acquire("Prayer potion(4)", needPot, { method = "bank" })
        end

        phase = "ENGAGE_DEMON"
        local out = api.combat.fight({
            target = { npc = "Lesser demon" },
            pick = "nearest",
            area = { min_x = 3218, min_z = 3212, max_x = 3232, max_z = 3226, level = 0 },
            style = "ranged",
            rangedMode = "rapid",
            prayer = true,
            food = true,
            potions = true,
            budgetTicks = 90,
        })
        if out.kind == "done" and out.value ~= nil and out.value.report ~= nil then
            swings += out.value.report.swings
            foodUsed += out.value.report.food
        end
        phase = "DONE"
        api.stop("Lesser demon bout complete")
    end,
    onPaint = function(ctx: PaintContext)
        ctx.fillStyle = "rgba(18, 12, 28, 0.9)"
        ctx:fillRect(10, 10, 260, 74)
        ctx.font = "12px sans-serif"
        ctx.fillStyle = "#34d399"
        ctx:fillText("Lesser Demon Farmer [" .. phase .. "]", 18, 28)
        ctx.font = "11px monospace"
        ctx.fillStyle = "#e2e8f0"
        ctx:fillText(string.format("Arrows:%d | Swings:%d | Food:%d", arrows, swings, foodUsed), 18, 52)
    end,
    onStop = function(reason: string)
        api.log("Demon Farmer stopped:", reason, "arrows=" .. tostring(arrows), "swings=" .. tostring(swings))
    end,
}
