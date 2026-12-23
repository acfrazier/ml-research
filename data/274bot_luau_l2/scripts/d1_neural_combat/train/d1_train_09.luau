manifest {
    apiVersion = 2,
    name = "Waterfall Fire Giants Resupply",
    version = "1.0.0",
    author = "carol",
    description = "Banks Shark and Prayer potions, walks to Fire Giants, and runs neural PvE with Camelot ripcord.",
    category = "Combat",
    tags = { "pve", "banking", "neural-combat" },
    settings = {
        food = { type = "string", default = "Shark", label = "Food" },
        min_food = { type = "number", default = 4, min = 1, max = 16, label = "Restock Below" },
    },
    capabilities = {},
}

local FIRE_GIANT_ID = 110
local WATERFALL_TILE = { x = 2566, z = 9890, level = 0 }
local CAMELOT_TELE = 1174

local function resupply(api: Api, foodName: string): boolean
    if api.bank.openNearest().status ~= "done" then return false end
    api.bank.depositAll()
    if (api.bank.count(foodName) or 0) == 0 then
        api.bank.close()
        api.stop("Out of " .. foodName .. " in bank")
    end
    api.bank.withdraw(foodName, "Withdraw-10")
    api.bank.withdraw("Prayer potion(4)", "Withdraw-1")
    api.bank.close()
    return true
end

return {
    tick = function(api: Api)
        local foodName = api.settings.str("food", "Shark")
        local minFood = math.floor(api.settings.num("min_food", 4))
        if api.inventory.count(foodName) < minFood then
            if not resupply(api, foodName) then return end
        end
        api.walk.near(WATERFALL_TILE.x, WATERFALL_TILE.z, WATERFALL_TILE.level, 3, { allowDangerZones = true })
        local res = api.combat.neural({
            policy = "pve",
            stochastic = false,
            stopOnNpcDead = FIRE_GIANT_ID,
            maxTicks = 210,
            fleeHpPct = 28,
            fleeOutOfPrayer = false,
            emergencyHp = 18,
        })
        api.log("Fire Giant session:", res.outcome, res.reason or "")
        if res.outcome == "flee" then
            api.interface.button(CAMELOT_TELE)
            api.wait()
            api.interface.button(5623)
        end
        api.wait()
    end,
}
