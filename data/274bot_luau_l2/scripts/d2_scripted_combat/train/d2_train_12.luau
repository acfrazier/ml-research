manifest {
    apiVersion = 2,
    name = "Bloodveld Full Slayer Trip",
    version = "1.1.0",
    author = "dave",
    description = "Full bank-equip-fight-loot loop for Bloodvelds with controlled melee and HUD.",
    category = "Combat",
    tags = { "slayer", "melee", "banking", "looting" },
    settings = {
        food = { type = "string", default = "Lobster", label = "Food" },
    },
    capabilities = {},
}

local trip = { kills = 0, trips = 0, status = "Starting" }

local function bankTrip(api: Api, food: string)
    trip.status = "Banking"
    if api.bank.openNearest().status ~= "done" then return end
    api.bank.depositAll()
    if (api.bank.count(food) or 0) > 0 then
        api.bank.withdraw(food, "Withdraw-10")
    end
    if (api.bank.count("Prayer potion(4)") or 0) > 0 then
        api.bank.withdraw("Prayer potion(4)", "Withdraw-1")
    end
    api.bank.close()
    trip.trips += 1
end

return {
    tick = function(api: Api)
        local food = api.settings.str("food", "Lobster")
        if api.inventory.count(food) < 2 then
            bankTrip(api, food)
        end
        if api.equipment.count("Rune scimitar") == 0 and api.inventory.count("Rune scimitar") > 0 then
            api.equipment.wear("Rune scimitar")
        end
        trip.status = "Slaying Bloodveld"
        local out = api.combat.fight({
            target = { npc = "Bloodveld" },
            pick = "nearest",
            notTargetingOthers = true,
            style = "melee",
            meleeMode = "controlled",
            prayer = true,
            food = true,
            potions = true,
        })
        if out.kind == "done" and out.value and out.value.report and out.value.report["end"] == "killed" then
            trip.kills += 1
        end
        local coins = api.ground({ name = "Coins", radius = 8 })
        if #coins > 0 then
            local c = coins[1]
            api.interact.obj(c.tile.x, c.tile.z, c.tile.level, "Take", c.id)
        end
        api.wait()
    end,
    onPaint = function(ctx: PaintContext)
        ctx.fillStyle = "rgba(22, 10, 18, 0.78)"
        ctx:fillRect(10, 10, 224, 52)
        ctx.fillStyle = "#ffbfd8"
        ctx.font = "12px sans-serif"
        ctx:fillText("Bloodvelds  kills: " .. trip.kills .. "  trips: " .. trip.trips, 18, 28)
        ctx:fillText("Status: " .. trip.status, 18, 48)
    end,
    onStop = function(reason: string)
        api.log("Bloodveld manager stopped:", reason, "kills:", trip.kills)
    end,
}
